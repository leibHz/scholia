# Scholia

O Scholia é um assistente de estudos para o seu próprio material. Você envia PDFs como apostilas, slides e anotações de aula e faz perguntas em português. As respostas vêm somente desses arquivos, e cada afirmação cita o arquivo e a página de origem, como `[apostila.pdf, p. 12]`. Se a resposta não estiver nos documentos, o Scholia avisa, em vez de chutar.

Ele funciona com qualquer provedor compatível com a API da OpenAI, escolhido pela URL base. Dá para rodar tudo localmente, sem internet, ou combinar um modelo de chat na nuvem com embeddings locais.

Versão em inglês: [README.md](README.md)

## Recursos

- Envio de um ou mais PDFs, processados em segundo plano
- Extração de texto página por página
- OCR para páginas escaneadas, rodando localmente e sem custo
- Modelo de visão opcional para gráficos, diagramas e tabelas, desligado por padrão
- Chunks nunca atravessam a fronteira de uma página, então cada citação aponta para uma página exata
- Respostas em streaming, com citações e fontes expansíveis
- Conversas salvas no banco, com um modal para continuar conversas anteriores
- Escolha, por conversa, de quais documentos o modelo pode consultar, aplicada no servidor
- Reindexação quando o modelo de embeddings muda
- Relatório por documento, mostrando de onde veio o texto de cada página (texto, OCR ou modelo de visão) e quais páginas ficaram sem texto legível

## Como funciona

1. Os PDFs são checados por extensão, tipo MIME, tamanho e cabeçalho, depois salvos com um nome UUID. O processamento roda em segundo plano.
2. O pypdf lê cada página. Páginas sem texto selecionável passam pelo OCR. Se o modelo de visão estiver ligado, ele descreve figuras ou transcreve páginas que o OCR não consegue ler. Veja [docs/OCR_AND_VISION.md](docs/OCR_AND_VISION.md).
3. Cada página é dividida em chunks de 800 caracteres, com sobreposição de 120. Os chunks são vetorizados em lotes e guardados no SQLite como vetores float32 normalizados.
4. O modelo de chat decide quando consultar os documentos, por meio de tool calling, e só consulta os documentos selecionados para a conversa. Modelos sem suporte a tools usam um modo alternativo, que busca antes de responder.
5. A resposta chega em streaming (Server-Sent Events), com citações e lista de fontes. A pergunta e a resposta são salvas na conversa quando a resposta termina sem erros.
6. Trocar o modelo de embeddings marca os documentos afetados como desatualizados. Eles ficam fora da busca até você rodar `POST /documents/reindex`.

## Início rápido

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # edite o arquivo; veja docs/RUNNING.md
uvicorn app.main:app --reload
```

Abra http://localhost:8000. A documentação Swagger fica em http://localhost:8000/docs.

Se a configuração estiver incompleta ou inválida, a aplicação para na inicialização e lista todos os problemas encontrados.

## Principais configurações

| Variável | Padrão | O que controla |
|---|---|---|
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | obrigatórias | Modelo de chat |
| `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL` | obrigatórias | Modelo de embeddings |
| `EMBEDDING_PROFILE` | `none` | Formato de consulta e de documento: `qwen3`, `e5` ou `none` |
| `OCR_ENABLED` | `true` | OCR para páginas sem texto selecionável |
| `VISION_ENABLED` | `false` | Modelo multimodal opcional |
| `VISION_SCOPE` | `figures` | `figures` descreve só páginas com imagem; `all` verifica todas |
| `VISION_MAX_PAGES` | `0` | Limite de chamadas de visão por documento (0 significa sem limite) |

A lista completa está em `.env.example`, e cada opção é explicada em [docs/RUNNING.md](docs/RUNNING.md).

## Testes

```bash
python -m pytest tests/ -v
```

A suíte tem 120 testes, e nenhum chama um modelo remoto. Os embeddings dos testes vêm de um fake determinístico. Os testes de OCR usam o motor RapidOCR local de verdade e são pulados automaticamente se ele não estiver instalado. As conversas, o escopo de documentos e as rotas de conversa são testados. O loop do agente de chat em si não tem testes automatizados no momento. Teste-o com os exemplos de `curl` em [docs/RUNNING.md](docs/RUNNING.md). O motivo está em [docs/DECISIONS.md](docs/DECISIONS.md).

## Documentação

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): diagramas, pipelines de ingestão e de chat, e camadas do código
- [docs/RUNNING.md](docs/RUNNING.md): cenários de configuração com Ollama, LM Studio, vLLM e OpenRouter, além de exemplos com `curl`
- [docs/EMBEDDINGS.md](docs/EMBEDDINGS.md): os perfis `qwen3`, `e5` e `none`, e como escolher um
- [docs/OCR_AND_VISION.md](docs/OCR_AND_VISION.md): como páginas escaneadas e figuras são lidas, e como reduzir custos
- [docs/DECISIONS.md](docs/DECISIONS.md): o motivo das principais escolhas

## Endpoints

| Método | Rota | Descrição |
|---|---|---|
| GET | `/` | Interface principal |
| GET | `/health` | Status da aplicação e configuração dos provedores |
| POST | `/documents` | Envio de PDFs (multipart) |
| GET | `/documents` | Lista de documentos com status, páginas e chunks |
| GET | `/documents/{id}` | Detalhes do documento, incluindo o relatório de extração |
| DELETE | `/documents/{id}` | Exclui o documento, seus chunks e o arquivo |
| POST | `/documents/reindex` | Regenera os vetores (por padrão, só os desatualizados) |
| POST | `/chat` | Pergunta e `session_id`; a resposta chega em eventos SSE (`session`, `token`, `sources`, `error`, `done`) |
| GET | `/sessions` | Conversas salvas, da mais recente para a mais antiga |
| POST | `/sessions` | Cria uma conversa, opcionalmente com os documentos que ela pode consultar |
| GET | `/sessions/{id}` | Abre uma conversa com mensagens e fontes |
| PATCH | `/sessions/{id}` | Renomeia ou muda os documentos que ela pode consultar |
| DELETE | `/sessions/{id}` | Exclui a conversa e suas mensagens |

## Estrutura do projeto

```
app/                    aplicação FastAPI
  api/                  rotas
  schemas/              modelos Pydantic de entrada e saída
  services/             ingestão, OCR, visão, busca, agente de chat, clientes dos provedores
  db/                   conexões, repositórios SQL e schema
  config.py             configurações lidas do ambiente
static/ templates/      interface em HTML, CSS e JavaScript puros
tests/                  testes unitários, de integração e de endpoints
docs/                   documentação
data/                   criada em tempo de execução (banco SQLite e uploads); não versionar
.env.example            modelo de configuração
```
