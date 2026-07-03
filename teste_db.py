import os
from supabase import create_client
from dotenv import load_dotenv

# Carrega o .env
load_dotenv()

url = os.getenv("SUPABASE_URL")
key = os.getenv("SUPABASE_KEY")

print(f"URL detectada: {url}")
print(f"Chave detectada (início): {key[:10]}...")

supabase = create_client(url, key)

print("--- TESTANDO CONEXÃO ---")

# Tenta ler a tabela de estoque sem filtros (deve listar qualquer coisa)
try:
    res = supabase.table("estoque").select("*").limit(2).execute()
    print("Sucesso na conexão!")
    print(f"Dados retornados: {res.data}")
    
    # Se isso retornar [], o problema é a chave (API key) ou a tabela está vazia.
    if len(res.data) == 0:
        print("ATENÇÃO: A tabela retornou VAZIA. Verifique se a tabela correta foi selecionada ou se a chave é de ADMIN.")
except Exception as e:
    print(f"ERRO CRÍTICO: {e}")