import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from supabase import create_client, Client
import pulp
from dotenv import load_dotenv

load_dotenv()

# Conexão com chave de administrador
supabase: Client = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))

app = FastAPI(title="Motor Aviário Fácil - API")

class DadosLote(BaseModel):
    user_id: str
    linhagem: str
    idade_semanas: int
    temperatura_ambiente: float
    peso_batida_kg: float

@app.post("/api/v1/formular")
def formular_racao(dados: DadosLote):
    # Debug de Segurança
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

    # 3. Buscar Catálogo
    res_cat = supabase.table("catalogo_oficial").select("*").in_("nome_ingrediente", list(estoque_map.keys())).execute()
    ingredientes = {i["nome_ingrediente"]: i for i in res_cat.data}

    # 4. Motor de Otimização (PuLP)
    prob = pulp.LpProblem("Formulacao_Custo_Minimo", pulp.LpMinimize)
    vars_ = {}

    for nome, cat in ingredientes.items():
        min_inc = (cat["limite_min_inclusao"] / 100) * dados.peso_batida_kg
        max_inc = (cat["limite_max_inclusao"] / 100) * dados.peso_batida_kg
        limite_fisico = min(max_inc, estoque_map[nome]["qtd"])
        vars_[nome] = pulp.LpVariable(f"x_{nome.replace(' ', '_')}", lowBound=min_inc, upBound=limite_fisico)

    # Custo Total
    prob += pulp.lpSum([vars_[n] * estoque_map[n]["preco"] for n in ingredientes]), "Custo"
    
    # Peso Total
    prob += pulp.lpSum([vars_[n] for n in ingredientes]) == dados.peso_batida_kg, "Peso_Total"
    
    # Proteína Fixa
    prob += pulp.lpSum([vars_[n] * (ingredientes[n]["proteina_bruta"]/100) for n in ingredientes]) >= (meta["meta_proteina_percent"]/100) * dados.peso_batida_kg, "Proteina"

    # RESTRIÇÃO DE TEMPERATURA (Energia Dinâmica)
    temp_limite = 25.0
    fator_ajuste = 0.007 
    energia_meta = meta["meta_energia_kcal"]
    
    if dados.temperatura_ambiente > temp_limite:
        energia_meta = meta["meta_energia_kcal"] * (1 + ((dados.temperatura_ambiente - temp_limite) * fator_ajuste))

    prob += pulp.lpSum([vars_[n] * ingredientes[n]["energia_metabolizavel_aves"] for n in ingredientes]) >= energia_meta * dados.peso_batida_kg, "Energia"

    # TRAVA BIOLÓGICA: EXTRATO ETÉREO
    limite_ee = meta.get("meta_extrato_etereo_max_percent", 5.0)
    prob += pulp.lpSum([vars_[n] * (ingredientes[n]["extrato_etereo"] / 100) for n in ingredientes]) <= (limite_ee / 100) * dados.peso_batida_kg, "Max_Extrato_Etereo"

    # MAPEAMENTO DINÂMICO DAS DEMAIS EXIGÊNCIAS (Ca, P, Na, AA)
    regras_nutricionais = {
        "meta_calcio_percent": "calcio",
        "meta_fosforo_percent": "fosforo_disponivel_aves",
        "meta_sodio_percent": "sodio",
        "meta_lisina_dig_percent": "lisina_dig",
        "meta_met_cis_dig_percent": "metionina_cistina_dig",
        "meta_treonina_dig_percent": "treonina_dig",
        "meta_triptofano_dig_percent": "triptofano_dig"
    }

    for meta_col, cat_col in regras_nutricionais.items():
        valor_meta = meta.get(meta_col)
        if valor_meta and valor_meta > 0:
            prob += pulp.lpSum([vars_[n] * (ingredientes[n][cat_col]/100) for n in ingredientes]) >= (valor_meta/100) * dados.peso_batida_kg, f"Req_{cat_col}"

    # Solução
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    
    if pulp.LpStatus[prob.status] != 'Optimal':
        raise HTTPException(status_code=400, detail="Inviável: estoque insuficiente ou metas impossíveis com os limites biológicos atuais.")

    return {"status": "sucesso", "custo_total": pulp.value(prob.objective), "receita": {n: round(v.varValue, 2) for n, v in vars_.items() if v.varValue > 0.001}}