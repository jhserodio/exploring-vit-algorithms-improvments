# Fase 4 — Harness A/B e perfis CPU/GPU da sandbox

**Estado:** instrumentação e aceitação CPU concluídas; **CUDA runtime ainda
não verificado na RTX 5070 Ti**, pois a CI hospedada não possui GPU.
Não houve implementação de novos kernels de pesquisa, otimização de ViT
ou medição de inferência DINOv2 GPU.

A Fase 4 prepara uma ferramenta para medir experimentos futuros;
**nenhum speedup observado nos mocks pode ser interpretado como avanço
algorítmico**.

## Entregas e contratos

- [Motor de benchmark A/B](../scripts/phase4_benchmark.py):
  agendamento pareado AB/BA com seed, warmup obrigatório em cada versão,
  repetições, coleta de métricas e análise estatística.
- [Temporizador CUDA opcional](../scripts/phase4_cuda.py):
  exige GPU física, NVIDIA driver e PyTorch com CUDA habilitado;
  instrumenta sincronização explícita, eventos GPU e tempo
  separado de H2D, kernel e D2H.
- [Perfis versionados](../experiments/configs/phase4-workloads.json):
  batch, dtype, tokens, tile, workers CPU 1/2/4/6/8, seed e limites.
- [JSON Schema](../experiments/schemas/benchmark-report.schema.json)
  e [validador estrito](../scripts/phase4_validate.py).
- [Testes adversariais](../scripts/test_phase4.py),
  [workflow CPU](../.github/workflows/phase4-benchmarks.yml)
  e [aceitação GPU local](../scripts/v4-gpu-benchmark.sh).

## 4.1 O que é medido

Por amostra do par A/B: ID de perfil, seed, revisão do ambiente,
backend solicitado e real, fonte de timing, sincronização e digest
de saída para correção.

| Campo | CPU no CI | CUDA opcional na máquina local |
| --- | --- | --- |
| End-to-end | \`time.perf_counter_ns\` | \`time.perf_counter_ns\` após \`torch.cuda.synchronize\` |
| Kernel/operador | Relógio CPU (inclui checksum e delay do mock) | **CUDA events** no stream do operador |
| H2D/D2H | \`null\` — não existem | **CUDA events** independentes |
| Memória de pico | \`tracemalloc\` e \`ru_maxrss\` do processo | \`torch.cuda.max_memory_allocated/reserved\` |
| Dispositivo | CPU declarado e executado | GPU CUDA física declarada e executada |
| Instrumentação real de GPU | **Não** | **Somente após execução local bem-sucedida** |

Observações: \`ru_maxrss\` é high-water mark do processo,
não necessariamente pico incremental de uma chamada;
\`tracemalloc\` não observa todas as alocações nativas.
\`max_memory_allocated\` mede alocações gerenciadas pelo
PyTorch no experimento; não representa uso de VRAM
de processos externos nem medição de kernels Rust arbitrários.
Future backend adapters devem informar seus limites e
instrumentadores. Nesta fase, o GPU smoke realiza apenas
soma/multiplicação e cópias, **não usa o CUDA Rust kernel
científico nem o forward DINOv2 na GPU**.

O profile CUDA requer \`nvidia-smi\` (driver),
\`nvcc\` (toolkit, na aceitação shell), PyTorch
compilado com CUDA, \`torch.cuda.is_available()\`
e \`torch.cuda.Event\` real. Falha de driver, OOM,
eventos inexistentes ou fallback CPU interrompem a execução,
geram JSON \`status=failed\` e **não passam o gate**.

## 4.2 Perfis de workload

| Perfil | Backend | Batch | Dtype | Tokens | Tile | Workers | Warmup | Pares |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| \`ci-cpu-mock\` | CPU | 1 | FP32 | 5 | 28 | 1 | 3 | 9 |
| \`cpu-operator-smoke\` | CPU | 2 | FP32 | 1370 | 518 | 4 | 5 | 15 |
| \`local-cuda-transfer-smoke\` | CUDA físico | 1 | FP32 | 1370 | 518 | 1 | 5 | 15 |

\`--workers\` permite escolher somente 1, 2, 4, 6 ou 8;
o runner usa \`ThreadPoolExecutor(max_workers=...)\`
e define OMP/OPENBLAS/RAYON_THREADS no processo.
Esta configuração controla a fixture e o ambiente;
**não demonstra escalabilidade**. Não realizar qualquer
inferência sobre desempenho de ViT por esses perfis.

Os dados de entrada são bytes determinísticos gerados
com seed **para teste matemático de checksum**, não
novas imagens, tiles ou máscaras. O benchmark **não
lê nem modifica** \`ORCA_512x512/\`.

## 4.3 Protocolo de comparação

1. Preparar as duas implementações sobre a **mesma fixture**
   e verificar igualdade pelo SHA-256 da saída.
2. Executar no mínimo **3 warmups por variante** e
   rejeitar relatórios incompletos.
3. Realizar no mínimo **7 pares A/B** com ordens
   **AB/BA alternadas**, primeira orientação escolhida
   por seed. O balanceamento reduz viés de posição e
   drift térmico, sem prometer eliminá-lo.
4. Calcular p50, p95, média, desvio-padrão, IQR, mínimo e máximo
   de A e B separadamente, além de kernel e transferências
   quando existirem.
5. Calcular razão de medianas \`median(A)/median(B)\`
   e **bootstrap pareado** (95% do intervalo de confiança),
   preservando as observações relacionadas de cada par.
   Classificação: \`faster\` somente se limite inferior da
   razão >1; \`slower\` se limite superior <1; senão
   \`inconclusive\`. Evita alegar speedup baseado
   em uma única execução.
6. Registrar ambiente, perfis, versão do Git, backend
   real e dados brutos de cada par. A CI publica resultados
   apenas da **fixture sintética de CPU**, sem pacientes.

Os mocks em CPU têm delays artificiais diferentes
justamente para comprovar que o sistema detecta
**ganho e queda conhecidos**. A razão observada
**não é** speedup de um algoritmo de pesquisa.

## 4.4 Testes negativos

A suíte rejeita explicitamente:

- warmup menor que 3, menos que 7 pares e bootstrap insuficiente;
- valores não finitos, tempos negativos/zero, estatística forjada,
  pares ausentes ou não intercalados e relatório de falha;
- divergência de digest de saída entre A e B;
- CUDA falsamente afirmado por timers CPU, backend diferente,
  H2D/D2H inexistentes, ausência de eventos/sincronização,
  memória GPU ausente;
- driver inexistente, execução OOM e falhas de dispositivo;
- configuração fora dos limites de batch/tile/tokens/workers;
- tentativa de tomar relatório de uma execução anterior
  como válido após uma falha (um JSON \`status=failed\`
  substitui o arquivo anterior).

## 4.5 Como executar

**Na CPU (CI e desktop comum):**

\`\`\`sh
python3 -m unittest discover -s scripts -p 'test_phase4.py' -v
python3 scripts/phase4_benchmark.py \
  --profile ci-cpu-mock \
  --output results/phase4/ci-benchmark.json
python3 scripts/phase4_validate.py \
  --input results/phase4/ci-benchmark.json --require-backend cpu

# Perfil alternativo com quatro workers e 1.370 tokens numéricos:
python3 scripts/phase4_benchmark.py \
  --profile cpu-operator-smoke --workers 4 \
  --output results/phase4/cpu-operators.json
\`\`\`

**Somente no host com NVIDIA/CUDA operacional:**

\`\`\`sh
# PyTorch deve ter build CUDA compatível com driver.
# O script exige CUDA real e não implementa fallback.
bash scripts/v4-gpu-benchmark.sh results/phase4/gpu
\`\`\`

Será produzido \`results/phase4/gpu/benchmark.json\`
**apenas se a execução local real passar**. Todos os
resultados ficam fora do controle de versão via \`.gitignore\`.

## Gate da Fase 4

- **Concluído em CI:** seleção de perfis, A/B pareado,
  comparador matemático, memória CPU, JSON, CI,
  testes de sinal positivo/negativo e falhas deliberadas.
- **Pronto para aceitar GPU:** instrumentador real com
  sincronização, CUDA events, memória e transferências;
  nenhuma medição de GPU foi inventada.
- **Validação operacional externa:** executar o script no
  host com RTX 5070 Ti, conservar resultados e marcar
  \`gpu-verified\` **somente depois de constatar sucesso**.

Escopo da branch permanece exclusivamente o sandbox; a
otimização e os estudos científicos pertencem a branches futuras.

## Evolução planejada — Fase 4-R (ainda aberta)

O benchmark atual **não** mede execução de operações injetadas no
DINOv2 real: o CI CPU usa checksum/sleep, o smoke CUDA usa operações
PyTorch elementares. O objetivo 4-R é construir um workload plugável
que meça a operação/bloco/forward executado pela Fase 3-R.

Os novos perfis declararão identidade das entradas/pesos, shape real,
camada/operador selecionado, precisão, backend, aquecimento/JIT e
método de medição. O gate numérico precede a análise de latência.
H2D/D2H e operação CUDA Rust não podem ser inferidos de eventos
medidos por um executor PyTorch independente.

**Aceite:** R4-01..R4-03 no
[plano completo](roadmap-refactor-3-7.md). Os testes anteriores de
estatística e detecção de falsos GPUs permanecem válidos.
