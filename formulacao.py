import os
import io
import uuid
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from supabase import create_client, Client
import pulp
from dotenv import load_dotenv
from fpdf import FPDF

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

load_dotenv()

# =================================================================
# INICIALIZAÇÃO E CONEXÕES
# =================================================================
supabase: Client = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))

app = FastAPI(title="Motor Aviário Fácil - API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"], 
    allow_headers=["*"],
)

# =================================================================
# MÁQUINA DE RAIO-X: CAPTURADOR DE ERRO 422 DETALHADO
# =================================================================
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    print(f"=== ERRO 422 DETALHADO ===")
    print(f"Erros: {exc.errors()}")
    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors(), "mensagem": "Erro de validação no Pydantic"}
    )

# =================================================================
# HEALTH CHECK
# =================================================================
@app.get("/health", tags=["Infraestrutura"])
def health_check():
    return {"status": "online", "motor": "Aviário Fácil"}


# =================================================================
# MODELOS DE DADOS
# =================================================================
class DadosLote(BaseModel):
    user_id: str = Field(alias="userId", default="")
    linhagem: str
    idade_semanas: int = Field(alias="idadeSemanas", default=0)
    temperatura_ambiente: float = Field(alias="temperaturaAmbiente", default=25.0)
    peso_batida_kg: float = Field(alias="pesoBatidaKg", default=100.0)

    class Config:
        populate_by_name = True

class ItemReceita(BaseModel):
    nome: str
    peso: float

    @field_validator('peso', mode='before')
    @classmethod
    def converter_peso(cls, v):
        if isinstance(v, str):
            return float(v.replace(',', '.'))
        return float(v)

class DadosConfirmacao(BaseModel):
    lote_id: str = Field(alias="loteId")
    nome_lote: str = Field(alias="nomeLote")
    fase: str = Field(alias="fase", default="Não informada") # <-- PORTA ABERTA PARA A FASE
    peso_batida_kg: float = Field(alias="pesoBatida")
    custo_total: float = Field(alias="custoTotal")
    composicao_nova: list[ItemReceita] = Field(alias="composicaoNova")

    class Config:
        populate_by_name = True

    @field_validator('peso_batida_kg', 'custo_total', mode='before')
    @classmethod
    def converter_para_float(cls, v):
        if isinstance(v, str):
            return float(v.replace(',', '.'))
        return float(v)


# =================================================================
# ENDPOINT 1: MOTOR DE FORMULAÇÃO MATEMÁTICA
# =================================================================
@app.post("/api/v1/formular")
def formular_racao(dados: DadosLote):
    user_id_limpo = dados.user_id.strip()
    
    # 1. Buscar Metas Nutricionais
    res_exig = supabase.table("exigencias_nutricionais").select("*") \
        .eq("linhagem", dados.linhagem) \
        .lte("semana_inicio", dados.idade_semanas) \
        .gte("semana_fim", dados.idade_semanas).execute()
    
    if not res_exig.data:
        raise HTTPException(status_code=404, detail="Meta nutricional não encontrada para esta idade/linhagem.")
    meta = res_exig.data[0]

    # 2. Buscar Estoque
    res_estoque = supabase.table("estoque").select("*") \
        .eq("user_id", user_id_limpo) \
        .gt("quantidade_atual", 0).execute()
    
    if not res_estoque.data:
        raise HTTPException(status_code=400, detail="Estoque vazio. Adicione ingredientes antes de formular.")
    
    estoque_map = {item["nome_produto"]: {"preco": float(item["preco_medio"] or 0), "qtd": float(item["quantidade_atual"])} for item in res_estoque.data}

    # 3. Buscar Catálogo Oficial
    res_cat = supabase.table("catalogo_oficial").select("*").in_("nome_ingrediente", list(estoque_map.keys())).execute()
    ingredientes = {i["nome_ingrediente"]: i for i in res_cat.data}

    # Auditoria de Sincronia
    ingredientes_sem_cadastro = set(estoque_map.keys()) - set(ingredientes.keys())
    if ingredientes_sem_cadastro:
        raise HTTPException(
            status_code=400, 
            detail=f"Falha de sincronia. Itens no estoque sem catálogo oficial: {', '.join(ingredientes_sem_cadastro)}"
        )

    FLEX_PISO_GERAL = 0.97       
    FLEX_PISO_MINERAL = 0.96     
    FLEX_TETO_CALCIO = 1.06      
    FLEX_TETO_MICRO_MINERAL = 1.35 

    motivos_falha = []
    
    peso_total_estoque = sum(estoque_map[n]["qtd"] for n in ingredientes)
    if peso_total_estoque < dados.peso_batida_kg:
        motivos_falha.append(f"Volume insuficiente: Você tem {round(peso_total_estoque, 2)}kg no estoque, mas pediu uma batida de {dados.peso_batida_kg}kg.")

    varredura_nutricional = [
        ("meta_proteina_percent", "proteina_bruta", "Proteína Bruta", FLEX_PISO_GERAL),
        ("meta_calcio_percent", "calcio", "Cálcio", FLEX_PISO_MINERAL),
        ("meta_fosforo_percent", "fosforo_disponivel_aves", "Fósforo Disponível", FLEX_PISO_MINERAL),
        ("meta_sodio_percent", "sodio", "Sódio", FLEX_PISO_MINERAL),
        ("meta_lisina_dig_percent", "lisina_dig", "Lisina", FLEX_PISO_GERAL),
        ("meta_met_cis_dig_percent", "metionina_cistina_dig", "Metionina+Cistina", FLEX_PISO_GERAL)
    ]

    for meta_col, cat_col, nome_amigavel, flex_piso in varredura_nutricional:
        valor_meta = meta.get(meta_col)
        if valor_meta and valor_meta > 0:
            exigencia_kg = (valor_meta / 100) * dados.peso_batida_kg * flex_piso
            max_disp_estoque = sum(estoque_map[n]["qtd"] * ((ingredientes[n].get(cat_col) or 0)/100) for n in ingredientes)
            
            if max_disp_estoque < exigencia_kg:
                motivos_falha.append(f"Déficit crítico de {nome_amigavel}: O estoque total fornece no máximo {round(max_disp_estoque, 3)}kg, mas a batida exige {round(exigencia_kg, 3)}kg.")

    if motivos_falha:
        raise HTTPException(
            status_code=400, 
            detail={
                "erro": "Impossível formular. O estoque físico não suporta a biologia da ave.",
                "diagnostico": motivos_falha
            }
        )

    # 4. Motor de Otimização (PuLP)
    prob = pulp.LpProblem("Formulacao_Custo_Minimo", pulp.LpMinimize)
    vars_ = {}

    for nome, cat in ingredientes.items():
        min_inc = (cat.get("limite_min_inclusao") or 0) / 100 * dados.peso_batida_kg
        max_inc = (cat.get("limite_max_inclusao") or 100) / 100 * dados.peso_batida_kg
        limite_fisico = min(max_inc, estoque_map[nome]["qtd"])
        
        if limite_fisico < min_inc:
            min_inc = 0.0 
            
        vars_[nome] = pulp.LpVariable(f"x_{nome.replace(' ', '_')}", lowBound=min_inc, upBound=limite_fisico)

    prob += pulp.lpSum([vars_[n] * estoque_map[n]["preco"] for n in ingredientes]), "Custo"
    prob += pulp.lpSum([vars_[n] for n in ingredientes]) == dados.peso_batida_kg, "Peso_Total"
    
    meta_pb = ((meta.get("meta_proteina_percent") or 0)/100) * dados.peso_batida_kg
    prob += pulp.lpSum([vars_[n] * ((ingredientes[n].get("proteina_bruta") or 0)/100) for n in ingredientes]) >= meta_pb * FLEX_PISO_GERAL, "Proteina"

    temp_limite = 25.0
    fator_ajuste = 0.007 
    energia_meta = meta.get("meta_energia_kcal") or 0
    semana_imunidade = 4 

    if dados.idade_semanas > semana_imunidade and dados.temperatura_ambiente > temp_limite:
        energia_meta = energia_meta * (1 + ((dados.temperatura_ambiente - temp_limite) * fator_ajuste))
    
    meta_en = energia_meta * dados.peso_batida_kg
    prob += pulp.lpSum([vars_[n] * (ingredientes[n].get("energia_metabolizavel_aves") or 0) for n in ingredientes]) >= meta_en * FLEX_PISO_GERAL, "Energia"

    limite_ee = (meta.get("meta_extrato_etereo_max_percent") or 5.0) / 100 * dados.peso_batida_kg
    prob += pulp.lpSum([vars_[n] * ((ingredientes[n].get("extrato_etereo") or 0) / 100) for n in ingredientes]) <= limite_ee * 1.15, "Max_Extrato_Etereo"

    valor_calcio = meta.get("meta_calcio_percent")
    if valor_calcio and valor_calcio > 0:
        req_ca = (valor_calcio / 100) * dados.peso_batida_kg
        prob += pulp.lpSum([vars_[n] * ((ingredientes[n].get("calcio") or 0)/100) for n in ingredientes]) >= req_ca * FLEX_PISO_MINERAL, "Req_Min_calcio"
        prob += pulp.lpSum([vars_[n] * ((ingredientes[n].get("calcio") or 0)/100) for n in ingredientes]) <= req_ca * FLEX_TETO_CALCIO, "Req_Max_calcio"

    regras_micro = {
        "meta_fosforo_percent": "fosforo_disponivel_aves",
        "meta_sodio_percent": "sodio"
    }
    for meta_col, cat_col in regras_micro.items():
        valor_meta = meta.get(meta_col)
        if valor_meta and valor_meta > 0:
            req_micro = (valor_meta / 100) * dados.peso_batida_kg
            prob += pulp.lpSum([vars_[n] * ((ingredientes[n].get(cat_col) or 0)/100) for n in ingredientes]) >= req_micro * FLEX_PISO_MINERAL, f"Req_Min_{cat_col}"
            prob += pulp.lpSum([vars_[n] * ((ingredientes[n].get(cat_col) or 0)/100) for n in ingredientes]) <= req_micro * FLEX_TETO_MICRO_MINERAL, f"Req_Max_{cat_col}"

    regras_aminoacidos = {
        "meta_lisina_dig_percent": "lisina_dig",
        "meta_met_cis_dig_percent": "metionina_cistina_dig", 
        "meta_treonina_dig_percent": "treonina_dig",
        "meta_triptofano_dig_percent": "triptofano_dig"
    }
    for meta_col, cat_col in regras_aminoacidos.items():
        valor_meta = meta.get(meta_col)
        if valor_meta and valor_meta > 0:
            req_aa = (valor_meta / 100) * dados.peso_batida_kg
            prob += pulp.lpSum([vars_[n] * ((ingredientes[n].get(cat_col) or 0)/100) for n in ingredientes]) >= req_aa * FLEX_PISO_GERAL, f"Req_Min_{cat_col}"

    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    
    if pulp.LpStatus[prob.status] != 'Optimal':
        raise HTTPException(
            status_code=400, 
            detail="Inviavel: O motor nao conseguiu encontrar uma combinacao. Verifique limites de inclusao ou conflitos extremos nos nutrientes."
        )

    return {
        "status": "sucesso", 
        "fase": meta.get("nome_fase", "Não informada"), # <-- FASE EXTRAÍDA DO BANCO
        "custo_total": pulp.value(prob.objective), 
        "receita": [{"nome": n, "peso": round(v.varValue, 3)} for n, v in vars_.items() if v.varValue > 0.001]
    }


# =================================================================
# ENDPOINT 2: O COMMIT E A ORDEM DE SERVIÇO (ATUALIZA O BANCO E GERA PDF)
# =================================================================
@app.post("/api/v1/confirmar-racao-pdf")
def confirmar_e_gerar_os(dados: DadosConfirmacao):
    res_lote = supabase.table("lotes").select("racao_atual").eq("id", dados.lote_id).execute()
    
    if not res_lote.data:
        raise HTTPException(status_code=404, detail="Lote não encontrado no banco de dados.")
    
    racao_antiga = res_lote.data[0].get("racao_atual") or {}
    teve_racao_anterior = bool(racao_antiga.get("composicao"))

    # INJEÇÃO DA FASE NO JSON QUE VAI PARA O BANCO DE DADOS
    nova_racao_json = {
        "fase": dados.fase,
        "custo_total": dados.custo_total,
        "composicao": [item.dict() for item in dados.composicao_nova]
    }
    supabase.table("lotes").update({"racao_atual": nova_racao_json}).eq("id", dados.lote_id).execute()

    try:
        pdf = FPDF(orientation="L", format="A4")
        pdf.add_page()
        
        pdf.set_font("helvetica", "B", 16)
        pdf.cell(0, 10, "ORDEM DE SERVICO: TRANSICAO E MISTURA DE RACAO", ln=True, align="C")
        pdf.ln(5)
        
        pdf.set_font("helvetica", "", 12)
        pdf.cell(0, 8, f"Lote/Galpao: {dados.nome_lote} | Lote ID: {dados.lote_id[:8]}...", ln=True)
        pdf.cell(0, 8, f"Fase Nutricional: {dados.fase}", ln=True) # <-- FASE IMPRESSA NO PDF
        pdf.cell(0, 8, f"Peso Diario da Batida: {dados.peso_batida_kg} kg", ln=True)
        pdf.ln(10)

        pdf.set_font("helvetica", "B", 12)
        pdf.cell(0, 8, "FORMULACAO DA RACAO NOVA (DESTINO):", ln=True)
        pdf.set_font("helvetica", "", 11)
        texto_nova = " | ".join([f"{item.nome}: {item.peso:.2f}kg" for item in dados.composicao_nova])
        pdf.multi_cell(0, 8, texto_nova)
        pdf.ln(10)

        pdf.set_font("helvetica", "B", 12)
        if teve_racao_anterior:
            pdf.cell(0, 10, "CRONOGRAMA RIGOROSO DE TRANSICAO (7 DIAS):", ln=True)
        else:
            pdf.cell(0, 10, "PRIMEIRA RACAO (SEM TRANSICAO NECESSARIA):", ln=True)
        
        pdf.set_font("helvetica", "B", 10)
        pdf.cell(30, 10, "DIA", border=1, align="C")
        pdf.cell(50, 10, "RACAO ANTIGA (KG)", border=1, align="C")
        pdf.cell(50, 10, "RACAO NOVA (KG)", border=1, align="C")
        pdf.cell(40, 10, "TOTAL (KG)", border=1, align="C")
        pdf.cell(80, 10, "ASSINATURA DO OPERADOR", border=1, align="C")
        pdf.ln(10)

        pdf.set_font("helvetica", "", 11)

        dias_transicao = [
            ("Dia 1", 0.75, 0.25),
            ("Dia 2", 0.75, 0.25),
            ("Dia 3", 0.50, 0.50),
            ("Dia 4", 0.50, 0.50),
            ("Dia 5", 0.25, 0.75),
            ("Dia 6", 0.25, 0.75),
            ("Dia 7", 0.00, 1.00),
        ]

        if not teve_racao_anterior:
            dias_transicao = [("Dia 1 em diante", 0.0, 1.0)]

        for dia_nome, perc_antiga, perc_nova in dias_transicao:
            kg_antiga = dados.peso_batida_kg * perc_antiga
            kg_nova = dados.peso_batida_kg * perc_nova
            
            pdf.cell(30, 12, dia_nome, border=1, align="C")
            pdf.cell(50, 12, f"{kg_antiga:.2f} kg", border=1, align="C")
            pdf.cell(50, 12, f"{kg_nova:.2f} kg", border=1, align="C")
            pdf.cell(40, 12, f"{dados.peso_batida_kg:.2f} kg", border=1, align="C")
            pdf.cell(80, 12, "", border=1, align="C")
            pdf.ln(12)

        pdf.ln(10)
        pdf.set_font("helvetica", "B", 10)
        pdf.set_text_color(200, 0, 0)
        pdf.cell(0, 10, "ATENCAO: Mudancas bruscas de racao sem respeitar a transicao acima causam queda letal na producao.", ln=True, align="C")
        
        pdf_bytes = pdf.output()
        
        hash_unico = uuid.uuid4().hex[:8]
        nome_lote_limpo = dados.nome_lote.replace(" ", "_").replace("/", "-")
        nome_arquivo = f"OS_Transicao_{nome_lote_limpo}_{hash_unico}.pdf"
        
        supabase.storage.from_("pdfs").upload(
            path=nome_arquivo, 
            file=bytes(pdf_bytes),
            file_options={"content-type": "application/pdf"}
        )
        
        url_publica = supabase.storage.from_("pdfs").get_public_url(nome_arquivo)
        
        return {
            "status": "sucesso", 
            "url_pdf": url_publica,
            "mensagem": "Ordem de Serviço gerada e arquivada."
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro crítico ao gerar e salvar a Ordem de Serviço: {str(e)}")