# Mini-RAG Local com Python e Ollama

Aplicação de recuperação aumentada por geração (RAG) que lê arquivos `.txt` da
pasta `docs/`, localiza os trechos mais relevantes para uma pergunta usando
TF-IDF e envia o contexto para um modelo local via Ollama. A resposta é exibida
em JSON.

## Requisitos

- Python 3.10 ou superior
- [Ollama](https://ollama.com/) instalado e em execução
- Modelo `qwen2.5:3b` (ou outro modelo local compatível)

## Instalação

Clone ou baixe este projeto e, a partir da pasta do projeto, crie e ative um
ambiente virtual:

```bash
python -m venv .venv
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

Baixe o modelo configurado no projeto:

```bash
ollama pull qwen2.5:3b
```

Se preferir outro modelo, altere `MODEL_NAME` em `main.py` para o nome
correspondente instalado no Ollama.

## Documentos

Coloque os arquivos de texto que deseja consultar na pasta `docs/`. São lidos
arquivos `.txt` diretamente nessa pasta; subpastas não são percorridas.

Se `docs/` não existir ao iniciar a aplicação, ela será criada junto com um
arquivo de exemplo. Se a pasta existir, mas não contiver arquivos `.txt`, a
aplicação informará que não encontrou documentos.

## Como executar

Com o Ollama em execução e os documentos adicionados:

```bash
python main.py
```

Digite sua pergunta quando solicitado. A busca considera até três trechos
relevantes. Se nenhum trecho corresponder à consulta, a aplicação informa que
não encontrou conteúdo relevante sem chamar o modelo.

## Formato da resposta

A aplicação pede ao modelo uma resposta JSON com estas chaves:

```json
{
  "resumo": "Resposta objetiva baseada no contexto.",
  "fontes": ["documento.txt"],
  "confianca": "alta"
}
```

`confianca` deve ser `alta`, `media` ou `baixa`. A resposta é validada antes de
ser exibida. Embora o prompt oriente o modelo a responder apenas com base nos
trechos recuperados, a qualidade e a fidelidade da resposta dependem do modelo.

## Testes

Execute os testes automatizados com:

```bash
python -m unittest discover -s tests -v
```

Os testes não precisam de uma instância do Ollama: a chamada HTTP é simulada.
