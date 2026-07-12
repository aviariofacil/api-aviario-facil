import os
import io
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from supabase import create_client, Client
import pulp
from dotenv import load_dotenv
from fpdf import FPDF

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
# MODELOS DE DADOS (Pydantic)
# =================================================================
class DadosLote(BaseModel):
    user_id: str
    linhagem: str
    idade_semanas: int
    temperatura_ambiente: float
    peso_batida_kg: float

class ItemReceita(BaseModel):
    nome: str
    peso: float

class DadosRelatorio(BaseModel):
    lote: str
    peso_total: float
    custo_total: float
    composicao: list[ItemReceita]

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

    # --- PARÂMETROS DE FLEXIBILIDADE NUTRICIONAL ---
    FLEX_PISO_GERAL = 0.97       
    FLEX_PISO_MINERAL = 0.96     
    FLEX_TETO_CALCIO = 1.06      
    FLEX_TETO_MICRO_MINERAL = 1.35 

    # --- SCANNER DE DIAGNÓSTICO (PRE-FLIGHT CHECK) ---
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

    # Custo Total e Peso Estrito
    prob += pulp.lpSum([vars_[n] * estoque_map[n]["preco"] for n in ingredientes]), "Custo"
    prob += pulp.lpSum([vars_[n] for n in ingredientes]) == dados.peso_batida_kg, "Peso_Total"
    
    # Proteína
    meta_pb = ((meta.get("meta_proteina_percent") or 0)/100) * dados.peso_batida_kg
    prob += pulp.lpSum([vars_[n] * ((ingredientes[n].get("proteina_bruta") or 0)/100) for n in ingredientes]) >= meta_pb * FLEX_PISO_GERAL, "Proteina"

    # --- ENERGIA (Ajuste de Estresse Térmico Inteligente) ---
    temp_limite = 25.0
    fator_ajuste = 0.007 
    energia_meta = meta.get("meta_energia_kcal") or 0
    semana_imunidade = 4 

    if dados.idade_semanas > semana_imunidade and dados.temperatura_ambiente > temp_limite:
        energia_meta = energia_meta * (1 + ((dados.temperatura_ambiente - temp_limite) * fator_ajuste))
    
    meta_en = energia_meta * dados.peso_batida_kg
    prob += pulp.lpSum([vars_[n] * (ingredientes[n].get("energia_metabolizavel_aves") or 0) for n in ingredientes]) >= meta_en * FLEX_PISO_GERAL, "Energia"

    # Gordura Máxima
    limite_ee = (meta.get("meta_extrato_etereo_max_percent") or 5.0) / 100 * dados.peso_batida_kg
    prob += pulp.lpSum([vars_[n] * ((ingredientes[n].get("extrato_etereo") or 0) / 100) for n in ingredientes]) <= limite_ee * 1.15, "Max_Extrato_Etereo"

    # --- MINERAIS ---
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

    # --- AMINOÁCIDOS ---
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

    # Execução do Solver
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    
    if pulp.LpStatus[prob.status] != 'Optimal':
        raise HTTPException(
            status_code=400, 
            detail="Inviavel: O motor nao conseguiu encontrar uma combinacao. Verifique limites de inclusao ou conflitos extremos nos nutrientes."
        )

    return {
        "status": "sucesso", 
        "custo_total": pulp.value(prob.objective), 
        "receita": [{"nome": n, "peso": round(v.varValue, 3)} for n, v in vars_.items() if v.varValue > 0.001]
    }

# =================================================================
# ENDPOINT 2: GERADOR DE RELATÓRIO PDF (BLINDADO)
# =================================================================
@app.post("/api/v1/gerar-pdf")
def gerar_pdf(dados: DadosRelatorio):
    try:
        pdf = FPDF()
        pdf.add_page()
        
        # Cabeçalho
        pdf.set_font("helvetica", "B", 16)
        pdf.cell(0, 10, "Receita Oficial - Formulacao Inteligente", ln=True, align="C")
        pdf.ln(5)
        
        # Informações Gerais
        pdf.set_font("helvetica", "", 12)
        pdf.cell(0, 8, f"Lote/Identificacao: {dados.lote}", ln=True)
        pdf.cell(0, 8, f"Peso da Batida: {dados.peso_total} kg", ln=True)
        pdf.cell(0, 8, f"Custo Total Estimado: R$ {dados.custo_total:.2f}", ln=True)
        pdf.ln(10)
        
        # Tabela de Ingredientes - Cabeçalho
        pdf.set_font("helvetica", "B", 12)
        pdf.cell(100, 10, "Ingrediente", border=1)
        pdf.cell(50, 10, "Quantidade (kg)", border=1, ln=True, align="C")
        
        # Tabela de Ingredientes - Linhas
        pdf.set_font("helvetica", "", 12)
        for item in dados.composicao:
            pdf.cell(100, 10, item.nome, border=1)
            pdf.cell(50, 10, f"{item.peso:.3f}", border=1, ln=True, align="C")
            
        # Rodapé
        pdf.ln(10)
        pdf.set_font("helvetica", "I", 10)
        pdf.cell(0, 10, "Gerado pelo sistema Motor Aviario Facil", ln=True, align="C")
        
        # Converter para binário e atirar via Streaming
        pdf_bytes = pdf.output()
        
        return StreamingResponse(
            io.BytesIO(bytes(pdf_bytes)), 
            media_type="application/pdf", 
            headers={"Content-Disposition": "attachment; filename=receita_aviario.pdf"}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro ao gerar documento: {str(e)}")