# Memória em agentes conversacionais

Que informação o agente precisa manter quando o usuário muda de ideia? Este estudo compara janela deslizante, resumo incremental e recuperação vetorial em conversas sintéticas.

## Reagendamento

[**Abrir a demonstração interativa**](https://gabriel-abi-acl.github.io/eval-harness/) · [Ver os testes de memória](tests/test_reschedule.py)

> “Vamos marcar para quinta às 15h?”<br>
> “Melhor na sexta, no mesmo horário.”

O dia mudou. O horário aparece uma única vez, na primeira mensagem. Se a memória guardar apenas a segunda, falta informação para confirmar a reunião.

| Mensagens visíveis | Dia recuperado | Horário recuperado | Decisão |
| --- | --- | --- | --- |
| Apenas a primeira | quinta | 15:00 | Pedido inicial |
| As duas, em ordem | sexta | 15:00 | Consultar a agenda |
| Apenas a segunda | sexta | Desconhecido | Pedir o horário |

**Experimente com Python 3.11 ou superior.** A demonstração usa apenas a biblioteca padrão. Na raiz do repositório, execute o módulo a partir de `src`.

```bash
cd src
python -m agent_memory_study.reschedule
```

```json
{"day": "sexta", "time": "15:00"}
```

Agora limite a [janela de memória](src/agent_memory_study/memory/window.py) a uma mensagem. A execução termina com código 2 e informa que falta o horário anterior. O último comando volta à raiz.

```bash
python -m agent_memory_study.reschedule --window 1
cd ..
```

A função [`resolve_request`](src/agent_memory_study/reschedule.py) recebe as mensagens do usuário em ordem e atualiza os campos citados em cada fala. Para testar outro horário, passe uma fala por argumento, por exemplo `"Terça às 9h" "Pode ser às 14h30?"`. A gramática é restrita a uma reunião, dias da semana e horários como `9h`, `9h30` e `09:30`. Alternativas ambíguas e pedidos incompletos geram `ValueError`.

A etapa seguinte usa o [estudo de ferramentas](https://github.com/Gabriel-Abi-Acl/tool-calling-study) para consultar uma agenda simulada. A [demonstração integrada](https://github.com/Gabriel-Abi-Acl/eval-harness#reagendamento) verifica o que acontece se a confirmação se perder depois da gravação.

## O que o estudo compara

| Estratégia | O que guarda | Hipótese a testar |
| --- | --- | --- |
| [Janela](src/agent_memory_study/memory/window.py) | Últimas `WINDOW_SIZE` mensagens | Quando a primeira mensagem sair, o horário se perde. |
| [Resumo](src/agent_memory_study/memory/summary.py) | Texto condensado e `SUMMARY_RECENT_LIMIT` mensagens recentes | Um resumo pode conservar o dia antigo. |
| [Recuperação vetorial](src/agent_memory_study/memory/vector.py) | As `VECTOR_TOP_K` mensagens mais próximas da pergunta | Um trecho parecido pode tomar o lugar do fato relevante. |

O exemplo de agenda é determinístico. **A comparação com modelos reais ainda está em aberto.** O modo padrão usa respostas simuladas e embeddings por hashing para verificar a execução local.

## Reproduzir a avaliação

Use Python 3.11+ e [uv](https://docs.astral.sh/uv/). Na raiz do projeto, instale as dependências e execute as três estratégias sobre o [diálogo de reagendamento](data/eval/reschedule.v1.jsonl).

```bash
uv sync --frozen
uv run evaluate-memory --strategy all --dialogues data/eval/reschedule.v1.jsonl --output-dir eval-out/reagendamento
```

O arquivo separa duas perguntas após a mudança de plano. A primeira exige recuperar `15h` da mensagem original. A segunda exige que `sexta` substitua `quinta`. Os [testes da demonstração](tests/test_reschedule.py) conferem também a combinação dos campos em um único pedido.

Para avaliar os **25 diálogos sintéticos** do [conjunto v1](data/eval/dialogues.v1.jsonl), execute o comando abaixo. O caso de reagendamento fica separado para preservar o conjunto histórico.

```bash
uv run evaluate-memory --strategy all --output-dir eval-out/v1
```

O relatório em `summary.md` e `summary.csv` agrupa as sondagens por estratégia e tipo. O arquivo `records.jsonl` permite inspecionar cada resposta, os fatos presentes no contexto, falhas, tokens, latência e custo estimado. Com o provedor simulado, a resposta padrão é fixa. O fato pode estar disponível mesmo se a resposta estiver errada.

<details>
<summary><strong>Metodologia e critérios de avaliação</strong></summary>

O [carregador](src/agent_memory_study/eval_dialogues.py) valida as conversas antes da avaliação. Cada fato aparece literalmente em um único turno. Cada pergunta vem depois dos fatos citados e o gabarito contém os valores esperados. O [executor](src/agent_memory_study/runner.py) reproduz os turnos originais e chama o modelo apenas nas perguntas de avaliação. A resposta gerada fica fora do histórico dos turnos seguintes.

A v1 contém cinco sondagens de cada tipo.

| Tipo | Critério |
| --- | --- |
| `immediate_recall` | A pergunta vem até dois turnos depois do fato. |
| `delayed_recall` | O intervalo entre fato e pergunta é de pelo menos oito turnos. |
| `fact_update` | Um fato substitui outro por meio de `supersedes`. O gabarito descarta o valor antigo. |
| `multi_hop` | A resposta une fatos de dois turnos diferentes, sem correções. |
| `distractor` | Um dado concorrente aparece entre o alvo e a pergunta. |

O [cálculo de métricas](src/agent_memory_study/metrics.py) verifica separadamente a presença literal dos fatos relevantes no contexto e a igualdade da resposta com o gabarito após normalização de caixa, Unicode, pontuação e espaços. A opção `--judge` consulta um juiz de paráfrases quando essa igualdade falha.

A mesma sondagem pode receber mais de um rótulo de falha.

- `forgotten_fact` indica que faltou pelo menos um fato relevante.
- `stale_summary` indica que um resumo contém o valor substituído em uma correção. A simples presença da mensagem antiga na janela não ativa esse rótulo.
- `retrieved_distractor` indica que o contexto contém o dado concorrente, mesmo se o alvo também estiver presente.

Com `WINDOW_SIZE=8`, um fato no turno 0 ainda está disponível quando a pergunta chega no turno 8. Reduza a janela para observar a perda. Com `SUMMARY_RECENT_LIMIT=4`, os quatro turnos anteriores à pergunta de correção da v1 ainda cabem no histórico literal.

</details>

<details>
<summary><strong>Configuração, provedores e custos</strong></summary>

O processo lê variáveis de ambiente. Consulte [`.env.example`](.env.example) para os nomes e valores iniciais. O carregamento de um arquivo `.env` é manual. Para operar localmente, mantenha `LLM_PROVIDER=fake` e `EMBEDDING_PROVIDER=fake`.

- Use `--limit 2` para restringir o número de conversas e `--strategy window --strategy vector` para escolher estratégias.
- `--fake-reply` define a resposta fixa do provedor local. O resumo local concatena trechos. O juiz simulado não avalia equivalência semântica.
- Para uma execução com serviços externos, configure `OPENAI_API_KEY` no ambiente e selecione `openai` em `LLM_PROVIDER` e/ou `EMBEDDING_PROVIDER`. Isso pode gerar cobrança. Mantenha credenciais fora do Git.
- O [cliente](src/agent_memory_study/llm_runtime.py) repete falhas de transporte e erros HTTP 408, 429, 500, 502, 503 e 504. Respeita `Retry-After` em segundos ou usa espera exponencial com limite. O cache de chat em `--cache-dir` ou `LLM_CACHE_DIR` cobre respostas, juiz e resumo. Embeddings ficam fora dele.
- A latência da resposta inclui as tentativas. Quando falta a contagem da API, a [estimativa](src/agent_memory_study/usage.py) usa um token a cada quatro caracteres, arredondando para cima por mensagem. O relatório distingue tokens de resposta e de memória. Acertos de cache e modelos sem preço configurado podem aparecer com custo zero. Para ajustar o preço do chat, defina `PROMPT_USD_PER_MILLION` e `COMPLETION_USD_PER_MILLION` juntos.

</details>

## Testes

A [integração contínua](.github/workflows/ci.yml) executa as verificações em Python 3.12. A suíte usa dados sintéticos, sem credenciais nem chamadas de rede.

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```
