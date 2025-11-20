from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import io
import torch
from transformers import pipeline
from pix2text import Pix2Text
from datetime import datetime
import traceback
import json

app = Flask(__name__)
CORS(app)  # Permite requisições de aplicativos mobile

# Variáveis globais para os modelos
p2t = None
qwen_pipe = None

def processar_texto(texto):
    """
    Processa o texto: remove $$, mantém quebras de linha, remove espaços em branco
    """
    if texto is None:
        return None
    
    # Converter para string se não for
    if not isinstance(texto, str):
        texto_processado = str(texto)
    else:
        texto_processado = texto
    
    # Remover todos os $$
    texto_processado = texto_processado.replace('$$', '')
    
    # Remover espaços em branco (mas manter quebras de linha)
    # Primeiro, substituir quebras de linha por um marcador temporário
    texto_processado = texto_processado.replace('\n', '|||QUEBRA_LINHA|||')
    # Remover todos os espaços
    texto_processado = texto_processado.replace(' ', '')
    # Restaurar quebras de linha
    texto_processado = texto_processado.replace('|||QUEBRA_LINHA|||', '\n')
    
    return texto_processado

def get_pix2text():
    """
    Retorna o modelo Pix2Text (deve estar carregado previamente)
    """
    global p2t
    return p2t if p2t != "ERROR" and p2t is not None else None

def get_qwen_model():
    """
    Retorna o modelo Qwen3 (deve estar carregado previamente)
    """
    global qwen_pipe
    return qwen_pipe if qwen_pipe != "ERROR" and qwen_pipe is not None else None

def carregar_modelos():
    """
    Carrega todos os modelos na inicialização da aplicação
    """
    global p2t, qwen_pipe
    
    print("\n" + "=" * 80)
    print("Iniciando carregamento dos modelos...")
    print("=" * 80)
    
    # Carregar modelo Pix2Text
    try:
        print("\nCarregando modelo Pix2Text...")
        p2t = Pix2Text()
        print("Modelo Pix2Text carregado com sucesso!")
    except Exception as e:
        print(f"Erro ao inicializar Pix2Text: {e}")
        traceback.print_exc()
        p2t = "ERROR"
    
    # Carregar modelo Qwen3
    try:
        print("\nCarregando modelo Qwen3-4B-Instruct...")
        qwen_pipe = pipeline("text-generation", model="Qwen/Qwen3-4B-Instruct-2507")
        print("Modelo Qwen3 carregado com sucesso!")
    except Exception as e:
        print(f"Erro ao inicializar Qwen3: {e}")
        traceback.print_exc()
        qwen_pipe = "ERROR"
    
    print("=" * 80)
    print("Carregamento de modelos concluido!")
    print("=" * 80 + "\n")

def extrair_texto_imagem(img):
    """
    Extrai texto de uma imagem usando Pix2Text
    Retorna o texto processado
    """
    p2t_model = get_pix2text()
    if p2t_model is None:
        raise Exception("Pix2Text não está disponível")
    
    texto_final = ""
    
    # Método 1: Processar página completa (mais completo)
    """try:
        pagina = p2t_model(img)
        if hasattr(pagina, 'elements') and pagina.elements:
            textos_encontrados = []
            for elemento in pagina.elements:
                if hasattr(elemento, 'text') and elemento.text:
                    texto_processado = processar_texto(elemento.text)
                    if texto_processado:
                        textos_encontrados.append(texto_processado)
            
            if textos_encontrados:
                texto_final = "\n".join(textos_encontrados)
    except Exception as e:
        print(f"⚠️ Erro no método de página completa: {e}")
    
    # Método 2: Se não encontrou nada, tentar recognize_text
    if not texto_final:"""
    try:
        texto = p2t_model.recognize_text(img)
        if texto:
            texto_final = processar_texto(texto)
    except Exception as e:
        print(f"Aviso: Erro no recognize_text: {e}")
    
    # Método 3: Último recurso - recognize geral
    if not texto_final:
        try:
            result = p2t_model.recognize(img)
            if isinstance(result, list):
                textos = []
                for item in result:
                    if isinstance(item, dict):
                        for value in item.values():
                            if isinstance(value, str):
                                texto_proc = processar_texto(value)
                                if texto_proc:
                                    textos.append(texto_proc)
                    elif isinstance(item, str):
                        texto_proc = processar_texto(item)
                        if texto_proc:
                            textos.append(texto_proc)
                if textos:
                    texto_final = "\n".join(textos)
            elif isinstance(result, str):
                texto_final = processar_texto(result)
        except Exception as e:
            print(f"Aviso: Erro no recognize: {e}")
    
    return texto_final.strip()

def criar_prompt_por_acao(texto_extraido, acao="padrao"):
    """
    Cria um prompt personalizado baseado na ação solicitada
    """
    acoes_validas = {
        "explicacao": f"Por favor, explique detalhadamente o seguinte conteúdo extraído de uma imagem:\n\n{texto_extraido}\n\nForneça uma explicação clara e didática.",
        "resumo": f"Por favor, faça um resumo conciso do seguinte conteúdo extraído de uma imagem:\n\n{texto_extraido}\n\nDestaque os pontos principais.",
        "traducao": f"Por favor, traduza o seguinte conteúdo extraído de uma imagem para português brasileiro:\n\n{texto_extraido}\n\nMantenha a formatação e estrutura quando possível.",
        "resolver": f"Por favor, resolva ou calcule o seguinte problema/conteúdo matemático extraído de uma imagem:\n\n{texto_extraido}\n\nMostre os passos da solução de forma clara.",
        "analise": f"Por favor, analise o seguinte conteúdo extraído de uma imagem:\n\n{texto_extraido}\n\nForneça uma análise detalhada e insights relevantes.",
        "corrigir": f"Por favor, corrija e melhore o seguinte texto extraído de uma imagem:\n\n{texto_extraido}\n\nCorrija erros ortográficos, gramaticais e melhore a clareza.",
        "expandir": f"Por favor, expanda e desenvolva o seguinte conteúdo extraído de uma imagem:\n\n{texto_extraido}\n\nAdicione mais detalhes e contexto relevante.",
        "simplificar": f"Por favor, simplifique o seguinte conteúdo extraído de uma imagem, tornando-o mais fácil de entender:\n\n{texto_extraido}\n\nUse linguagem simples e clara.",
        "padrao": f"Por favor, interprete e escreva o que você entende deste texto extraido, sendo um problema ou uma resolução:\n\n{texto_extraido}\n\n escreva-a sem uso de latex e dê sua opinião de forma simples e em poucas palavras, evite dizer a resolução correta, mas pode dar dicas sobre o caminho certo para resolver ou se for uma questão, convide o usuário a enviar sua resolução" # Sem modificação no prompt
    }
    
    # Retornar prompt baseado na ação, ou padrão se ação inválida
    return acoes_validas.get(acao.lower(), acoes_validas["padrao"])

def gerar_resposta_ia(texto_extraido, acao="padrao", historico=None):
    """
    Gera resposta do modelo Qwen3 baseado no texto extraído e ação solicitada
    Suporta histórico de conversação para manter contexto
    
    Args:
        texto_extraido: Texto extraído da imagem
        acao: Ação a ser executada (padrao, explicacao, resumo, etc.)
        historico: Lista de mensagens anteriores no formato [{"role": "user/assistant", "content": "..."}]
    
    Returns:
        Tupla (resposta_ia, historico_atualizado)
    """
    qwen_model = get_qwen_model()
    if qwen_model is None:
        raise Exception("Modelo Qwen3 não está disponível")
    
    # Criar prompt personalizado baseado na ação
    prompt = criar_prompt_por_acao(texto_extraido, acao)
    
    # Preparar mensagens para o modelo
    messages = []
    messages.append({"role": "system", "content": "Você é um assistente de resolução de problemas matemáticos e deve responder de forma clara, objetiva e curta. Responda em português brasileiro. E considere alguns erros de digitação simples em meio a resolução do usuário,como 'I' ser 1 ou 'A' ser 4, etc."})
    
    # Adicionar histórico anterior se fornecido
    if historico and isinstance(historico, list):
        # Validar e adicionar mensagens do histórico
        for msg in historico:
            if isinstance(msg, dict) and "role" in msg and "content" in msg:
                role = msg.get("role", "").lower()
                content = msg.get("content", "")
                # Aceitar apenas roles válidos
                if role in ["user", "assistant", "system"]:
                    messages.append({"role": role, "content": str(content)})
    
    # Adicionar a mensagem atual do usuário
    messages.append({"role": "user", "content": prompt})
    
    # Gerar resposta
    outputs = qwen_model(
        messages,
        max_new_tokens=512,
        temperature=0.7,
        do_sample=True,
        return_full_text=False
    )
    
    # Extrair a resposta gerada
    assistant_message = ""
    if isinstance(outputs, list) and len(outputs) > 0:
        if isinstance(outputs[0], dict):
            assistant_message = (
                outputs[0].get("generated_text", "") or 
                outputs[0].get("content", "") or
                str(outputs[0])
            )
        else:
            assistant_message = str(outputs[0])
    else:
        assistant_message = str(outputs)
    
    # Limpar a mensagem
    assistant_message = assistant_message.strip()
    
    if not assistant_message:
        assistant_message = "Desculpe, não consegui gerar uma resposta."
    
    # Construir histórico atualizado incluindo a nova resposta
    historico_atualizado = messages.copy()  # Inclui todas as mensagens anteriores + mensagem atual do usuário
    historico_atualizado.append({"role": "assistant", "content": assistant_message})
    
    return assistant_message, historico_atualizado

@app.route('/processar-imagem', methods=['POST'])
def processar_imagem():
    """
    Endpoint principal que recebe uma imagem, extrai texto com Pix2Text
    e gera resposta com Qwen3
    """
    try:
        print(f"Nova requisicao recebida em {datetime.now().isoformat()}")
        print("=" * 80)
        print(f"Metodo: {request.method}")
        print(f"URL: {request.url}")
        print(f"Endpoint: {request.path}")
        
        # Mostrar headers
        print("\nHeaders:")
        for key, value in request.headers:
            print(f"   {key}: {value}")
        
        # Mostrar query parameters
        if request.args:
            print("\nQuery Parameters:")
            for key, value in request.args.items():
                print(f"   {key}: {value}")
        
        # Mostrar form data
        if request.form:
            print("\nForm Data:")
            for key, value in request.form.items():
                # Truncar valores muito longos (como histórico JSON)
                if key == 'historico' and len(str(value)) > 200:
                    print(f"   {key}: {str(value)[:200]}... (truncado, tamanho total: {len(str(value))} caracteres)")
                else:
                    print(f"   {key}: {value}")
        
        # Mostrar files
        if request.files:
            print("\nFiles:")
            for key, file in request.files.items():
                print(f"   {key}: {file.filename} (tipo: {file.content_type})")
        
        # Mostrar JSON body (se houver)
        if request.is_json:
            try:
                json_data = request.get_json()
                print("\nJSON Body:")
                print(f"   {json.dumps(json_data, indent=2, ensure_ascii=False)}")
            except Exception as e:
                print(f"\nAviso: Erro ao processar JSON body: {e}")
        
        print("=" * 80)
        print()
        
        # Verificar se há arquivo na requisição
        if 'image' not in request.files:
            print("Erro: Nenhuma imagem enviada na requisicao")
            return jsonify({
                'erro': 'Nenhuma imagem enviada',
                'codigo': 'SEM_IMAGEM',
                'detalhes': 'O campo "image" é obrigatório na requisição'
            }), 400
        
        file = request.files['image']
        if file.filename == '':
            print("Erro: Arquivo vazio enviado")
            return jsonify({
                'erro': 'Nenhum arquivo selecionado',
                'codigo': 'ARQUIVO_VAZIO',
                'detalhes': 'O arquivo de imagem está vazio'
            }), 400
        
        ### Salvar imagem no diretório img
        ##file_path = f"img/celular/img{file.filename}"
        ##file.save(file_path)

        # Ler e processar imagem
        print("Processando imagem...")
        image_bytes = file.read()
        img = Image.open(io.BytesIO(image_bytes))
        
        # Converter para RGB se necessário
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        print(f"Imagem carregada: {img.size}")
        
        # Extrair texto da imagem
        print("Extraindo texto da imagem com Pix2Text...")
        texto_extraido = extrair_texto_imagem(img)
        
        if not texto_extraido:
            print("Erro: Nao foi possivel extrair texto da imagem")
            return jsonify({
                'erro': 'Não foi possível extrair texto da imagem',
                'codigo': 'TEXTO_NAO_ENCONTRADO',
                'texto_extraido': '',
                'detalhes': 'A imagem pode não conter texto legível ou o modelo Pix2Text não conseguiu processá-la'
            }), 400
        
        print(f"Texto extraido: {texto_extraido[:100]}...")
        
        # Obter ação da requisição (se fornecida)
        acao = "padrao"  # Ação padrão
        
        # Tentar obter ação do form (multipart/form-data)
        if 'acao' in request.form:
            try:
                acao_data = request.form.get('acao')
                if isinstance(acao_data, str):
                    # Tentar fazer parse se for JSON string como '{"acao": "explicacao"}'
                    try:
                        acao_json = json.loads(acao_data)
                        if isinstance(acao_json, dict) and 'acao' in acao_json:
                            acao = acao_json.get('acao', 'padrao')
                        else:
                            acao = acao_data  # Se não tiver estrutura esperada, usar como texto
                    except (json.JSONDecodeError, TypeError):
                        # Se não for JSON válido, usar diretamente como texto
                        acao = acao_data.strip().lower() if acao_data else "padrao"
                else:
                    acao = str(acao_data).strip().lower() if acao_data else "padrao"
            except Exception as e:
                print(f"Aviso: Erro ao processar acao do form: {e}, usando padrao")
                acao = "padrao"
        
        # Validar se a ação é suportada
        acoes_validas = ["explicacao", "resumo", "traducao", "resolver", "analise", 
                         "corrigir", "expandir", "simplificar", "padrao"]
        if acao not in acoes_validas:
            print(f"Aviso: Acao '{acao}' nao reconhecida, usando 'padrao'")
            acao = "padrao"
        
        print(f"Acao solicitada: {acao}")
        
        # Obter histórico da requisição (se fornecido)
        historico = None
        try:
            # Tentar obter do form (multipart/form-data)
            if 'historico' in request.form:
                historico_data = request.form.get('historico')
                if historico_data:
                    try:
                        historico = json.loads(historico_data)
                        if not isinstance(historico, list):
                            historico = None
                            print("Aviso: Historico fornecido nao e uma lista, ignorando")
                    except (json.JSONDecodeError, TypeError) as e:
                        print(f"Aviso: Erro ao processar historico do form: {e}, ignorando")
                        historico = None
            
            # Tentar obter do JSON (application/json)
            if historico is None and request.is_json:
                json_data = request.get_json()
                if json_data and isinstance(json_data, dict) and 'historico' in json_data:
                    historico = json_data.get('historico')
                    if not isinstance(historico, list):
                        historico = None
                        print("Aviso: Historico fornecido no JSON nao e uma lista, ignorando")
        except Exception as e:
            print(f"Aviso: Erro ao processar historico: {e}, continuando sem historico")
            historico = None
        
        if historico:
            print(f"Historico recebido com {len(historico)} mensagens anteriores")
        
        # Gerar resposta com IA (agora com suporte a histórico)
        print("Gerando resposta com Qwen3...")
        try:
            resposta_ia, historico_atualizado = gerar_resposta_ia(texto_extraido, acao, historico)
        except Exception as e:
            print(f"Erro ao gerar resposta da IA: {e}")
            traceback.print_exc()
            return jsonify({
                'erro': f'Erro ao gerar resposta da IA: {str(e)}',
                'codigo': 'ERRO_GERACAO_IA',
                'texto_extraido': texto_extraido
            }), 500
        
        print(f"Resposta gerada: {resposta_ia[:100]}...")
        
        # Retornar resultado incluindo histórico atualizado
        return jsonify({
            'sucesso': True,
            'texto_extraido': texto_extraido,
            'resposta_ia': resposta_ia,
            'acao_utilizada': acao,
            'historico': historico_atualizado,  # Histórico completo atualizado
            'timestamp': datetime.now().isoformat()
        }), 200
        
    except Exception as e:
        print(f"Erro ao processar: {e}")
        traceback.print_exc()
        return jsonify({
            'erro': f'Erro interno: {str(e)}',
            'codigo': 'ERRO_INTERNO'
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    """
    Endpoint para verificar se a API está funcionando
    """
    status = {
        'status': 'OK',
        'timestamp': datetime.now().isoformat(),
        'modelos': {
            'pix2text': 'carregado' if p2t is not None and p2t != "ERROR" else 'não carregado',
            'qwen3': 'carregado' if qwen_pipe is not None and qwen_pipe != "ERROR" else 'não carregado'
        }
    }
    return jsonify(status), 200

@app.route('/', methods=['GET'])
def home():
    """
    Página inicial com informações da API
    """
    return jsonify({
        'api': 'Pix2Text + Qwen3 API',
        'versao': '1.0',
        'descricao': 'API para processar imagens com Pix2Text e gerar respostas com Qwen3',
        'endpoints': {
            'POST /processar-imagem': 'Processa imagem e retorna resposta da IA',
            'GET /health': 'Verifica status da API e modelos',
            'GET /': 'Informações da API'
        },
        'uso': {
            'metodo': 'POST',
            'endpoint': '/processar-imagem',
            'formato': 'multipart/form-data',
            'campos': {
                'image': 'Arquivo de imagem (obrigatório)',
                'acao': 'Ação a ser executada (opcional, JSON string ou texto)',
                'historico': 'Histórico de conversação anterior (opcional, JSON string com lista de mensagens)'
            },
            'acoes_disponiveis': {
                'explicacao': 'Explica detalhadamente o conteúdo da imagem',
                'resumo': 'Faz um resumo conciso do conteúdo',
                'traducao': 'Traduz o conteúdo para português brasileiro',
                'resolver': 'Resolve problemas matemáticos ou cálculos',
                'analise': 'Analisa o conteúdo e fornece insights',
                'corrigir': 'Corrige erros e melhora o texto',
                'expandir': 'Expande e desenvolve o conteúdo',
                'simplificar': 'Simplifica o conteúdo para facilitar compreensão',
                'padrao': 'Processa o texto sem modificação (padrão)'
            },
            'exemplo_requisicao': {
                'image': 'arquivo_imagem.jpg',
                'acao': '{"acao": "explicacao"}',  # ou simplesmente "explicacao"
                'historico': '[{"role": "user", "content": "mensagem anterior"}, {"role": "assistant", "content": "resposta anterior"}]'
            },
            'formato_historico': {
                'descricao': 'Lista de mensagens anteriores para manter contexto da conversa',
                'formato': '[{"role": "user"|"assistant"|"system", "content": "texto da mensagem"}]',
                'exemplo': [
                    {'role': 'user', 'content': 'Primeira pergunta sobre uma imagem'},
                    {'role': 'assistant', 'content': 'Resposta do assistente'},
                    {'role': 'user', 'content': 'Seguimento da conversa'}
                ]
            }
        },
        'resposta_sucesso': {
            'sucesso': True,
            'texto_extraido': 'Texto extraído da imagem',
            'resposta_ia': 'Resposta gerada pelo modelo Qwen3',
            'historico': 'Histórico completo atualizado incluindo a nova mensagem do assistente',
            'timestamp': 'ISO timestamp'
        }
    })

if __name__ == '__main__':
    print("Iniciando API Pix2Text + Qwen3...")
    print("Endpoints disponiveis:")
    print("   POST /processar-imagem - Processar imagem e gerar resposta")
    print("   GET /health - Status da API")
    print("   GET / - Informacoes da API")
    print()
    
    # Carregar modelos na inicialização
    carregar_modelos()
    
    # Verificar se os modelos foram carregados com sucesso
    if p2t is None or p2t == "ERROR":
        print("AVISO: Modelo Pix2Text nao foi carregado corretamente!")
    if qwen_pipe is None or qwen_pipe == "ERROR":
        print("AVISO: Modelo Qwen3 nao foi carregado corretamente!")
    
    # Obter a porta do ambiente ou usar 5000 como fallback
    import os
    port = int(os.environ.get("PORT", 5000))
    
    print(f"Iniciando servidor Flask na porta {port}...")
    print()
    
    # Iniciar a aplicação Flask
    app.run(debug=False, host='0.0.0.0', port=port, threaded=True)