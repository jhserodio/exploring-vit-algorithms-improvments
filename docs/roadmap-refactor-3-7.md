# Plano de refatoração da sandbox — Fases 3–7

> **Natureza:** especificação de trabalho, não implementação concluída. A branch
> `feat/updating-roadmap` altera documentação, gates e verificações do roadmap.
> Os novos trabalhos de execução/modelos/performance **continuam abertos**.
>
> **Base imutável:** V0, Fase 1 e Fase 2 de `feat/testing-background`,
> com os 200 pares RGB/máscara ORCA, proveniência técnica binária 0/255,
> e a implementação FP32 CPU DINOv2 Base validada contra Hugging Face.

## 0. Objetivo de pesquisa e separação dos estados

O experimento futuro deve aceitar uma implementação matemática candidata para
um operador do **Vision Transformer**, executá-la *dentro* do forward real
de um backbone congelado, verificar erros por operação e saída final e medir o
caminho realmente executado. Em seguida, quando existir avaliação de
histopatologia confiável, medir o efeito da mudança na tarefa de OSCC.

Os objetivos distintos nunca podem ser confundidos:

1. **Equivalência numérica:** mesmo operador matemático, implementação diferente
   (por exemplo, atenção exata com menor memória): corretude numérica vem antes
   da comparação de recursos.
2. **Aproximação algorítmica:** operador pode mudar o resultado sob uma política
   de tolerância/qualidade predeclarada. O relatório não pode chamar isso de
   equivalência bit a bit.
3. **Eficácia em OSCC:** requer referência clínica validada, desenho de estudo,
   split por pessoa/lâmina e cabeça/protocolo de tarefa. Os tokens espaciais
   DINOv2 não são automaticamente probabilidades de câncer.

Estados diferentes:

- `source-ready`: compilação CUDA sem execução física;
- `sandbox-ready`: configuração, oráculos, fixtures e mock E2E atuais;
- `algorithm-experiment-ready`: DINOv2 **real** recebe e executa candidato,
  há referência/trace/comparação/medição e registro íntegro;
- `gpu-verified`: kernels realmente executados na RTX local, com evidências;
- `clinical-evaluated`: task ground truth e métricas validadas, inexistentes hoje.

**Nenhuma etapa desta revisão implementa uma nova atenção, um otimizador,
classificador, segmentador ou forward CUDA DINOv2.**

## 1. Contratos congelados (V0, F1, F2)

| Fonte | Invariante | Prova/controle |
| --- | --- | --- |
| V0 | `facebook/dinov2-base`, revisão `f9e44c814b77203eaa57a6bdbbd535f21ede1415` | `docs/v0-validation.md`, workflow independente |
| V0 | SHA-256 dos pesos `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841`, quando os bytes estiverem presentes | comparar SHA efetivo, não apenas ID |
| V0 | 12 camadas, 12 cabeças, hidden 768; CLS+1369 patches; grade 37×37, mapa CHW | tests Rust + HF parity |
| F1 | Rust 1.100.0, CUDA toolkit 13.3, `cutile =0.5.0`; CPU independente do Rust CUDA | toolchain/locks/CI fonte |
| F1 | Device/dtype/layout explícitos, sem CPU fallback silencioso | operation_contract + negativos |
| F2 | 200 RGB/máscara ORCA originais 512×512, SHA por par, 400 PNGs congelados | manifest, Git tree lock e auditoria |
| F2 | Máscaras locais só 0/255; sem inferência automática de semântica clínica | política de proveniência |
| F2 | Imagem 512→592 CatmullRom→crop518, máscara nearest-neighbor, patches 14 | ORCA spatial tests |
| F2 | Nenhuma imagem ou máscara sintética nova, nenhum artefato de caso publicado | fixture policy e CI |
| F2 | ORCA train/test isolados por IDs TCGA **inferidos de nomes** | auditor, não cadastro clínico verificado |

O V0 original mantém `max_abs <= 0.001` e `relative_L2 <= 0.001`
para CLS/patches/hidden/map sob checkpoint e entrada originais.
Esses limites são da *paridade HF FP32 específica*, não um limiar universal
para versões aproximadas nem comparação rigorosa bit a bit de identidade.

## 2. Fase 3 — Adaptadores e injeção real [P0]

### 3.1 — Capacidades e execução de modelo

**Situação:** `ModelAdapter::forward_features` recebe imagem e devolve
`DenseFeatures`; `ModelCapabilities::validate` atualmente impõe CPU/FP32
e CLS. Isso é correto para os executores atuais e **não** autoriza
declarar CUDA como funcional.

**Entregas:**

- [ ] 3.1.1 Separar capacidades declaradas de disponibilidade de execução
      comprovada; estados `supported`, `unavailable`, `verified` explícitos.
- [ ] 3.1.2 Introduzir `ExperimentSpec` (modelo, checkpoint, dataset, operador,
      camada(s), implementation_id, device, dtype/layout, seed, tolerância).
- [ ] 3.1.3 Introduzir `ExperimentRunner`, preservando
      `ModelAdapter::forward_features` sem configuração como caminho legado V0.
- [ ] 3.1.4 ModelAdapter deve identificar checkpoint/preprocess/arquitetura e
      declarar output espacial; não possuir a semântica de benchmark ou task.
- [ ] 3.1.5 Não habilitar F16/BF16 nem CUDA até implementação + validação reais.

**Gate:** execução V0 sem especificação devolve as mesmas saídas e
capabilities; selecionar dispositivo indisponível falha sem fallback.

### 3.2 — Registry e modelos

**Situação:** Python `AdapterRegistry` impõe três registros
(exatamente dois mocks) e executa apenas comparações entre mocks.
O Rust contém `MockViT` e `DinoV2Base` reais, mas o registry não
orquestra a inferência do último.

- [ ] 3.2.1 Versionar `phase3-adapters.json` para distinção
      `reference-real`/`mock`/`candidate`, com migração para v1.
- [ ] 3.2.2 Remover a dependência conceitual do **total exato** de registros,
      preservando validação dos três registros existentes.
- [ ] 3.2.3 Comparar capability registrada com executor efetivo Rust e hash do
      checkpoint, quando carregado; não inferir funcionamento de uma entrada JSON.
- [ ] 3.2.4 Preservar `kernel_compatible` vs `spatial_compatible`: mesmo GEMM
      não significa semântica espacial igual entre patch14 e patch16.
- [ ] 3.2.5 Manter CLS/registers fora do mapa de patches;
      backbones sem CLS exigem output específico, não CLS fictício.
- [ ] 3.2.6 Preparar adição futura de backbones reais sem baixar novos pesos
      ou executar código remoto nesta branch.

**Gate:** DINOv2 real selecionável em CPU; mocks continuam funcionando;
modelo/despacho ausente, register-order incorreta e mismatch falham.

### 3.3 — OperationBackend, despacho e ablação

**Situação:** `AblationRouter::execute` chama `cpu_reference` sobre
fixtures; `DinoV2Base::forward_dense` chama diretamente Attention, Norm,
MLP e residual. O router **não participa do forward real**.

- [ ] 3.3.1 Criar `OperationBackend` independente de modelo;
      implementação deve executar de fato a operação sobre tensores reais,
      sem simplesmente copiar a saída do oráculo para simular candidatura.
- [ ] 3.3.2 Implementar despacho por `(block_index, operation_id)`, com
      política explícita para demais blocos: referência original.
- [ ] 3.3.3 Extrair pontos de injeção do `Attention::forward`,
      `EncoderBlock::forward` e componentes pertinentes sem mudar
      a sequência matemática, peso ou layout do baseline.
- [ ] 3.3.4 Introduzir inicialmente `reference`, `identity-wrapper` e
      `corrupt-first` **como candidatos de teste** dentro do forward real;
      exigir prova da rota selecionada via eventos/contadores.
- [ ] 3.3.5 Garantir falha para camada inválida, slot ausente,
      backend não suportado, device trocado ou entrada mutada.
- [ ] 3.3.6 Diferenciar `correctness` (comparação) de
      `execution_status` (executou/falhou/OOM/excluído).

**Gate:** a execução do DINOv2 real muda de rota quando configurada;
identidade preserva outputs e corrupção é detectada **dentro de camada real**.

### 3.4 — Semântica matemática dos operadores

- [ ] 3.4.1 Preservar contratos F1 (`ResidualAdd`, `Gemm`,
      `SoftmaxLast`, `LayerNorm`, `Gelu`).
- [ ] 3.4.2 Especificar `QKVProjection` e `ScaledDotProductAttention`
      com Q/K/V, heads, máscara opcional, escala, layout e shape.
- [ ] 3.4.3 Declarar epsilon e semântica da variância no LayerNorm,
      GELU exata vs aproximada, LayerScale e bias.
- [ ] 3.4.4 Declarar distinção entre equivalência exata, equivalência
      numérica sob tolerância e algoritmo aproximado.
- [ ] 3.4.5 Adicionar testes negativos para máscara inválida, overflow
      de shape, NaN/Inf, token permutation, dtype/device incompatíveis.

**Gate:** fixture F2 e contrato Rust executam a mesma operação definida;
tolerância só é escolhida com base na semântica/precisão, não para fazer
uma falha passar.

### 3.5 — Trace e features espaciais

- [ ] 3.5.1 Instrumentação opcional por camada/operador: entrada, saída,
      hash, shape, dtype, device, erro; tensors completos somente locais.
- [ ] 3.5.2 Capturar gates internos da atenção quando habilitado (Q,K,V,
      scores, probabilidades, context), sem materializar todos os scores
      em qualquer modo de produção ou benchmark.
- [ ] 3.5.3 Reutilizar `DenseFeatures` CLS/patches/CHW do V0,
      validar mesma ordem e geometria F2.
- [ ] 3.5.4 Testar propagação de perturbação até patches finais;
      distinguir propagação medida de detecção clínica.
- [ ] 3.5.5 Não publicar case IDs, tensores, pixels, masks, overlays.

**Gate:** trace desabilitado reproduz caminho original sem overhead
instrumental relevante; trace habilitado reporta a operação realmente
executada e não muda resultado numérico.

### 3.6 — CI, documentação e aceitação F3

- [ ] 3.6.1 Testes unitários rápidos sem pesos para contratos/mocks.
- [ ] 3.6.2 Teste pesado com checkpoint verdadeiro e DINOv2 CPU
      (referência, identidade e corrupção dentro do forward).
- [ ] 3.6.3 Reexecutar a paridade independente HF V0 sempre que
      `dinov2.rs`, dispatcher, API do modelo ou preprocess mudar.
- [ ] 3.6.4 Manter auditoria F2 (200 pares e locks) com gatilhos corretos.
- [ ] 3.6.5 Fazer PRs para a branch de integração antes de publicar resultados
      científicos; `GPU-verified` permanece pendente até logs locais reais.

**Gate F3 revisado:** F3 histórica continua marcada como concluída
**para mocks**; F3-R só fecha com despacho real e paridade V0.

## 3. Fase 4 — Medição dos operadores executados [P0/P1]

### 4.1 — Fonte e escopo do tempo

**Situação:** `phase4_benchmark.py` mede checksum/sleep; o GPU
`phase4_cuda.py` mede add/mul/cópias com torch. Nenhum desses reporta
latência de um operador DINOv2/CUDA Rust inserido no forward.

- [ ] 4.1.1 Preservar smoke CPU/GPU de F4, com rótulo inequívoco
      `instrumentation_only`.
- [ ] 4.1.2 Novo executor cronometrado ligado ao `OperationBackend` de F3-R,
      verificando nome/operação/shape e saída antes da medição.
- [ ] 4.1.3 Separar `operation_ms`, `block_ms`, `model_forward_ms`,
      `preprocess_ms`, `h2d_ms`, `d2h_ms`, `end_to_end_ms`.
- [ ] 4.1.4 Atribuir tipo e escopo da medição (CPU perf_counter,
      CUDA Event Rust/torch, GPU sincronização) sem atribuição cruzada.
- [ ] 4.1.5 Excluir custo de JIT da janela aquecida; registrar cold-start
      separadamente quando aplicável.

### 4.2 — Perfis e workload

- [ ] 4.2.1 Registrar shapes físicos dos tensores (B,H,N,D), layout,
      backend, etapa, pesos, número de blocos e política de cache.
- [ ] 4.2.2 Distinguir batch mock 2/4 do DINOv2 real que atualmente
      só aceita entrada [1,3,518,518].
- [ ] 4.2.3 Implementar workload de operação real e forward real
      somente com backend existente; manter seed/input/preprocess constantes.
- [ ] 4.2.4 Registrar uso de RAM/VRAM, throughput e p50/p95 quando medidos.

### 4.3 — Comparação e política de erro

- [ ] 4.3.1 Preservar AB/BA, warmup, pelo menos sete pares e
      bootstrap; timings não são gate flutuante de CI.
- [ ] 4.3.2 Correção antes do benchmark e digest da **operação medida**,
      não somente checksum de uma fixture separada.
- [ ] 4.3.3 Diferenciar candidato equivalente de aproximado:
      o segundo precisa de orçamento de erro/qualidade explícito.
- [ ] 4.3.4 Mesma entrada/pesos/processamento/hardware para A e B;
      não comparar CPU host com GPU e chamar de speedup de kernel.

### 4.4 — Testes adversariais

- [ ] 4.4.1 Falhar se candidatos medem operações distintas ou entradas diferentes.
- [ ] 4.4.2 Falhar se relatório GPU usa timing CPU ou se runtime desaparece.
- [ ] 4.4.3 Falhar se JIT/transferências estão ocultos, outcomes falsos,
      OOM incompleto ou benchmark de algoritmo incorreto.
- [ ] 4.4.4 Controlar CPU worker counts sem presumir ganhos com paralelismo.

**Gate F4-R:** A/B de um operador **realmente selecionado pela F3-R**,
com paridade e medidas de mesmo escopo; não demanda um novo otimizador.

## 4. Fase 5 — Ligação da proveniência ao experimento [P1]

### 5.1 — Casos e split

- [ ] 5.1.1 Preservar case/slide/core inferidos por nomes e splits originais.
- [ ] 5.1.2 Bloquear vazamento de derivados entre splits e uso do split
      `testing` para escolher tolerâncias, algoritmo ou thresholds.
- [ ] 5.1.3 Não promover a identificação inferida a cadastro médico confirmado.

### 5.2 — Transformações e resultados

- [ ] 5.2.1 Associar input ORCA SHA/preprocess/crop/grid
      ao `experiment_id` e ao digest de features.
- [ ] 5.2.2 Registrar apenas derivações numéricas e metadados rastreáveis,
      sem criar máscaras ou imagens independentes.
- [ ] 5.2.3 Não confundir o `crop_plan` descritivo com crop já executado.
- [ ] 5.2.4 Fazer round-trip de coordenadas tile→patch e validar contra F2.

### 5.3 — Semântica e direitos

- [ ] 5.3.1 Confirmar por fonte externa a origem binária 0/255,
      se possível; caso contrário, manter `unknown`.
- [ ] 5.3.2 Manter coordenadas WSI/magnificação/µm por pixel nulas
      sem evidência; não derivar fisicamente de 512px.
- [ ] 5.3.3 Não produzir métrica clínica (Dice/IoU de tumor,
      sensibilidade) até existir mapeamento de labels e
      protocolo de tarefa aprovado.
- [ ] 5.3.4 Manter a regra `do_not_redistribute_new_copies`;
      não alterar os 400 PNGs já rastreados automaticamente.

### 5.4 — Schemas de métrica

- [ ] 5.4.1 Preservar `mask_patch_coverage` e seu validador técnico.
- [ ] 5.4.2 Criar origem específica e schema versionado para
      `operation_measurement` (F3-R/F4-R), sem reinterpretar
      máscara como latência ou erro de modelo.
- [ ] 5.4.3 Publicar apenas resumo agregado; case-level permanece local.

**Gate F5-R:** cada medição tem cadeia verificável entrada→preprocess→
operação/execução→métrica; pendências de licença/labels continuam visíveis.

## 5. Fase 6 — Execuções identificáveis e independentes [P1]

### 6.1 — Schema de execução

- [ ] 6.1.1 Versionar `ExperimentManifest v2`, sem invalidar
      JSON v1 (leitura/compatibilidade testadas).
- [ ] 6.1.2 Adicionar `experiment_id`, `run_id`, `operation_id`,
      `layer_indices`, `implementation_id`, `implementation_hash`,
      modelo, input, hash de pesos **verificado quando carregados**,
      preprocess, device, dtype, tolerâncias, workload e tipo de tarefa.
- [ ] 6.1.3 O `kernel_revision` do smoke F1 não serve como fingerprint
      de implementação candidata.
- [ ] 6.1.4 Proteger resultado correto/erro e benchmark de mesmo run.

### 6.2 — Registro e comparação

- [ ] 6.2.1 Registrar duas **execuções novas**, nunca duas cópias do
      mesmo report em `run-a` e `run-b`.
- [ ] 6.2.2 Separar gates `integrity`, `correctness`, `performance`;
      razão de tempo sempre estatística/informativa até política robusta.
- [ ] 6.2.3 Permitir precisão numérica controlada para aproximação,
      sem forçar digest idêntico de todos os floats.
- [ ] 6.2.4 Preservar falhas, OOM e exclusões sem publicar
      caminhos, IDs TCGA ou dados privados.

### 6.3 — Artefatos

- [ ] 6.3.1 Preservar JSON endereçado por SHA256, CSV e Markdown;
      garantir integridade e escrita segura dos derivados.
- [ ] 6.3.2 Verificar código Git e pesos do processo executado;
      revisão textual HF não equivale a checksum de bytes.
- [ ] 6.3.3 Registrar ambiente físico aferido: CUDA runtime,
      driver, toolkit, GPU e execução efetiva, sem inferência.

**Gate F6-R:** execuções independentes auditáveis, comparação
entre candidato e referência válida, histórico de erro + tempo, sem
afirmações científicas/computacionais indevidas.

## 6. Fase 7 — Aceite integrado de algoritmo [P0/P1]

### 7.1 — Comandos

- [ ] 7.1.1 Preservar `make preflight`, `make test`,
      `make bench` e `make smoke-gpu` (F1/F7).
- [ ] 7.1.2 Adicionar comando explícito de aceite **CPU com checkpoint real**;
      não colocá-lo no smoke sem pesos.
- [ ] 7.1.3 Separar benchmark mock, operação real e forward completo.

### 7.2 — E2E e evidência

- [ ] 7.2.1 Pipeline imagem **existente**+checkpoint original→
      preprocessing V0→modelo real→despacho referência/identidade/corrupção→
      comparação CLS+patches→metadados do experimento.
- [ ] 7.2.2 E2E `identity` deve passar em operação e saída final.
- [ ] 7.2.3 E2E `corrupt` deve falhar na camada correta e registrar
      impacto nas features sem revelar tensores de casos.
- [ ] 7.2.4 Ensaio com ORCA valida source hashes/geo sem transformar
      a saída do backbone em diagnóstico de câncer.
- [ ] 7.2.5 Provar que `benchmark` mede a operação realmente executada,
      separando trace/debug do modo performance.

### 7.3 — CI e GPU operacional

- [ ] 7.3.1 Separar suíte rápida CPU/mocks da pesada checkpoint/HF;
      acionar paridade V0 também se mudar dispatcher, backend ou adaptador.
- [ ] 7.3.2 Ajustar triggers ao fluxo real de PR para a branch de
      integração, não somente pushes de `feat/testing-background`.
- [ ] 7.3.3 Preserve fonte CUDA compilada sem placa como `source-ready`;
      GPU local requer logs originais de `smoke-gpu` e dos operadores.
- [ ] 7.3.4 Atualizar checklist de hipótese (entrada, operador, camada,
      baseline, tolerância, seed, device, métricas, reporte, limitação).
- [ ] 7.3.5 Nenhuma otimização ou conclusão de OSCC deve ser incluída na
      branch de replanejamento.

**Gate F7-R:** a sandbox só recebe rótulo
`algorithm-experiment-ready` quando um executor real, com checkpoint,
aceitar um backend alternativo, detectar uma corrupção na rede, medir
trabalho comparável e escrever relatórios reproduzíveis.

## 7. Matriz de testes planejados

| Gate | O que prova | Fase responsável | Prioridade |
| --- | --- | --- | --- |
| `R3-01` | V0 sem spec preserva saída original | 3 | P0 |
| `R3-02` | V0 com referência explícita preserva saída | 3 | P0 |
| `R3-03` | Identidade é executada em camada real e passa | 3 | P0 |
| `R3-04` | Corrupção em camada real é capturada | 3 | P0 |
| `R3-05` | Layer index e operador desconhecidos falham | 3 | P0 |
| `R3-06` | Device/dtype/layout incompatível falha | 3 | P0 |
| `R3-07` | CLS/patches/registers preservados | 3 | P0 |
| `R3-08` | Trace opt-in reproduz resultado sem drift | 3 | P0 |
| `R3-09` | HF↔Rust CLS/patch/map continuam passando | 3 | P0 |
| `R4-01` | A/B de mesma operação, input e checkpoint | 4 | P0 |
| `R4-02` | Tempo medido pertence à operação selecionada | 4 | P0 |
| `R4-03` | JIT/transferências/device separados | 4 | P1 |
| `R5-01` | 200 pares ORCA e locks intactos | 5 | P0 |
| `R5-02` | Métrica sem origem é rejeitada | 5 | P1 |
| `R6-01` | Hash de código/weights/input não pode mudar ocultamente | 6 | P1 |
| `R6-02` | Runs são novos e independentes | 6 | P1 |
| `R7-01` | E2E real referência e identidade passam | 7 | P0 |
| `R7-02` | E2E real com corrupção falha explicitamente | 7 | P0 |
| `R7-03` | CI CPU + CUDA-source não alega runtime GPU | 7 | P0 |

A matriz inteira é *trabalho futuro*. Os gates já aprovados de
V0/F1/F2/F3-mock/F4-smoke/F5/F6-v1/F7-mock permanecem concluídos.

## 8. Execução incremental e dependências

1. **R1:** contratos F3 3.1–3.2, compatibilidade retroativa e fixtures;
2. **R2:** F3 3.3–3.5, despacho no forward e traces;
3. **R3:** F3 3.6, testes de corrupção em modelo real e HF parity;
4. **R4:** F4 medir operações reais; não depender de novo algoritmo;
5. **R5:** F5/F6 vincular inputs/implementação/execução/métricas;
6. **R6:** F7 integrar pipeline e workflows; revisar PR gates;
7. **Depois:** branches de hipótese matemática (atenção exata, seleção
   de tokens, multiescala) e somente então avaliação preditiva
   com rótulos/protocolo de OSCC confiáveis.

Dependência forte: **R2 → R4 → R5 → R6**.
F5 técnica já concluída continua existindo durante todas as etapas.
Não reescrever F1/F2 por causa de F3: corrigir primeiro os contratos
de integração acima delas.

## 9. Arquivos esperados na refatoração futura

| Arquivo | Ação |
| --- | --- |
| `motor_inferencia/src/dinov2.rs` | Injeção no forward mantendo método original |
| `motor_inferencia/src/experiment.rs` | ExperimentSpec, runner e dispatcher |
| `motor_inferencia/src/operation_contract.rs` | atenção/QKV semânticos, preservar contratos existentes |
| `motor_inferencia/src/lib.rs` | traits/exports versionados |
| `motor_inferencia/src/spatial.rs` | preservar CHW/patch order |
| `scripts/phase3_registry.py` | registry real + mock, capacidade e executor |
| `experiments/configs/phase3-adapters.json` | schema v2 migrável |
| `scripts/phase4_benchmark.py` | workload plugável, não só checksum sleep |
| `scripts/phase4_cuda.py` | distinguir medição torch da de CUDA Rust |
| `scripts/phase5_metrics.py` | origem para operation_measurement |
| `scripts/phase6_registry.py` | manifest v2 de execução real |
| `scripts/phase7_pipeline.py` | E2E real sem remover E2E mock |
| `.github/workflows/*.yml`, `Makefile` | CI e comandos após refatoração |

## 10. Sem alterações científicas nesta branch

Somente roadmap/documentos e testes **de consistência do plano** são
modificados em `feat/updating-roadmap`. Nenhuma tarefa 3-R..7-R é
marcada como concluída pela existência deste documento.
Os datasets, pesos, Rust, CUDA, fixtures, contratos V0/F1/F2,
workflows existentes e scripts de execução permanecem preservados.
