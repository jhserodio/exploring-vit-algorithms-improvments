# ViT Research Sandbox — Environment, Contracts, Tests & Benchmarks

**Baseline histórico:** implementação consolidada na antiga branch `feat/testing-background`, agora documentada na `main`.  
**Scope:** preparar uma sandbox reprodutível para investigar, no futuro,
otimizações matemáticas em backbones visuais (inicialmente DINOv2 Base) e
seu impacto sobre padrões histopatológicos de OSCC.  
**Hardware-alvo:** RTX 5070 Ti (sm_120) + Ryzen 7; características do host
devem ser registradas por scripts, não presumidas.  
**Toolchain-alvo:** Rust 2024, CUDA 13.3, NVIDIA CUDA Rust Tile
(`cutile = "=0.5.0"`), `ndarray` CPU como oráculo.

**Regra de escopo das fases 1–7 concluídas:** implementamos somente configuração,
ambiente, scaffolding, contratos, fixtures, oráculos, testes, benchmarks,
CI, relatórios e mecanismos de comparação. **Não implementamos nessa etapa novos
algoritmos de otimização, treinamento supervisionado, classificação de câncer,
segmentação clínica, nem o forward CUDA completo do modelo.** Esses são
trabalhos de futuras branches de experimentos, após a sandbox estar pronta.

**Semântica:** `[x]` significa tarefa concluída com código/configuração e
evidência de CI, quando aplicável. Compilação não demonstra execução na GPU;
uma comparação numérica não demonstra qualidade clínica.

## Arquitetura da sandbox

```text
Versioned Experiment Manifest / Seed / Model + Data Hash
                │
      Existing-image source registry + numeric operator fixtures
                │
    Reference Model / CPU Oracle  ─────────────┐
                │                              │
     Algorithm Candidate Interface             │
      (empty / mock / future work)             │
                │                              │
       CPU/GPU Backend Contracts               │
                │                              │
  Correctness Gate ← Compare Identical Inputs ┘
                │
    Runtime Profile (GPU / CPU / transfer)
                │
  Benchmark Repetitions / A-B Comparison
                │
  Versioned JSON/CSV Reports + Regression Gate
```

No benchmark pode atribuir melhoras a um algoritmo se o modelo, pesos, seed,
dataset, pré-processamento e hardware não forem controlados.

## V0 — Referência FP32 e tokens espaciais [CONCLUÍDA]

- [x] Base independente Rust/ndarray com checkpoint original DINOv2 Base.
- [x] `DenseFeatures` preserva CLS, 1.369 patches e mapa `[768,37,37]`.
- [x] Pré-processamento RGB e coordenadas de crop/patch testados.
- [x] Fixtures de contrato, CLI, Rustfmt e Clippy aprovados.
- [x] Oráculo Hugging Face com checkpoint e versões fixadas.
- [x] Paridade de CLS, 1.369 patches e mapa CHW demonstrada na
  [CI real](https://github.com/jhserodio/exploring-vit-algorithms-improvments/actions/runs/45245472357).

**Evidência:** [docs/v0-validation.md](docs/v0-validation.md).
É uma referência matematicamente comparável, não um sistema de diagnóstico.

## Fase 1 — Provisionamento Rust / CUDA e smoke tests da sandbox [CONCLUÍDA]

**Objetivo:** disponibilizar dois ambientes isolados e reproduzíveis, com
comandos de build, checagem do projeto e testes de infraestrutura.
**Não exige implementar outro forward neural nem executar uma melhoria
algorítmica.** Ver [PHASE1.md](PHASE1.md) e
[docs/phase1-design.md](docs/phase1-design.md).

- [x] Separar imagens `Dockerfile.cpu` (Rust CPU) e `Dockerfile`
  (CUDA 13.3 + Rust), mantendo Compose com perfis independentes.
- [x] Fixar o `cutile` GPU, os `Cargo.lock` e a toolchain Rust **1.100.0**
  em configuração central, Docker e workflows.
- [x] Oferecer contratos de shape, dtype, layout e device para os operadores
  a serem comparados, com rejeição explícita de fallback GPU→CPU.
- [x] Adicionar kernels **smoke/fixture** (residual, softmax, GEMM) para
  testar toolchain; não são alterações de algoritmo de pesquisa.
- [x] Instalar CI CUDA-source sem GPU e CI CPU com testes, Rustfmt,
  Clippy, CLI, `--locked`, verificação de referências obsoletas e
  build automático da imagem CPU.
- [x] Adicionar script de preflight offline, testes automáticos de configuração,
  verificação de sintaxe Bash e validação da configuração Docker Compose.
- [x] Disponibilizar script local para verificar e registrar GPU, driver,
  toolkit, Rust, commit e saída dos smoke tests **sem fallback**.
- [x] Documentar env `DATA_DIR`, `MODEL_DIR`, SELinux Fedora, comandos de
  execução e a distinção entre `source-ready` e `gpu-verified`.

**Encerramento da Fase 1:** validação confirmada na
[CI CPU/preflight](https://github.com/jhserodio/exploring-vit-algorithms-improvments/actions/runs/45262400561) e na [CI CUDA-source](https://github.com/jhserodio/exploring-vit-algorithms-improvments/actions/runs/45262400586); os novos
testes de versionamento e build do Docker estão incorporados à CI.
**Critério de aceite:** CI CPU e CUDA-source passam;
`sandbox_preflight.py` e `docker compose config` passam sem GPU;
ambientes e scripts locais estão documentados. **O teste da RTX 5070 Ti
continua pendente como validação de hardware do futuro executor, não como
prova falsa de execução atual.** Cheque a execução em
[docs/phase1-design.md](docs/phase1-design.md).

## Fase 2 — Harness sobre o acervo ORCA 512×512 [CONCLUÍDA]

**Escopo concluído:** a branch contém um harness reprodutível que compara
operações matemáticas e detecta regressões espaciais sobre **200 pares
RGB/máscara ORCA existentes**, com entrada imutável e 0/255 como
**classes binárias técnicas**, sem afirmar semântica médica independente.
Nenhum algoritmo novo, modelo treinado ou máscara gerada.
[Especificação/aceite](docs/phase2-test-harness.md) ·
[proveniência e direitos](docs/orca-source-policy.md).

### 2.0 — Inventário, origem e snapshot [CONCLUÍDA]

- [x] Registrar os **200 pares** originais (100 training, 100 testing)
  RGB8/máscara grayscale8 de 512×512, sem arquivos órfãos/duplicados.
- [x] Auditar todos os 400 PNGs, CRC, hashes, 101 prefixos de
  casos TCGA, **sem interseção entre os splits**.
- [x] Verificar a presença apenas de intensidades de máscara **0/255**,
  não das três classes descritas para o ORCA original.
- [x] Medir baseline geométrico de risco do crop V0:
  aproximadamente **8,78% dos pixels 255** fora do crop;
  59/200 máscaras perdem mais de 10% nessa aproximação.
- [x] Documentar fontes originais, citação, restrição educacional e
  o **status não confirmado** da origem da variante binária,
  mapeamento clínico e licença de redistribuição; ver
  [política de fontes](docs/orca-source-policy.md).
  **A confirmação externa permanece uma pendência da Fase 5**.
- [x] Congelar **manifest de 200 pares com SHA-256 por imagem e máscara**,
  split, caso/core, labels e preprocess, em
  [`experiments/fixtures/orca-manifest.json`](experiments/fixtures/orca-manifest.json);
  proteger bytes do acervo via Git tree SHA em
  [`orca-source-lock.json`](experiments/configs/orca-source-lock.json).

### 2.A — Manifest, parsing e catálogo [CONCLUÍDA]

- [x] Schema JSON versionado dos 200 pares
  ([`orca-manifest.schema.json`](experiments/schemas/orca-manifest.schema.json)),
  com hashes, IDs, shape, dtype/layout, seed, device, tolerâncias e
  semântica de anotação **não presumida**.
- [x] Parser **read-only** com verificação de hash SHA-256,
  formato PNG, classe, dimensão, nome/imagem/máscara e path traversal.
- [x] Catálogo de fixtures numéricas: GEMM, residual, softmax,
  LayerNorm, GELU, QKV, atenção mascarada e projeção de patch,
  incluindo logits extremos e tokens de largura 1.370.
- [x] Validar que cores de um mesmo caso TCGA não atravessam os
  splits originais, com testes negativos de metadados e IDs.

### 2.B — Oráculos, candidatos mock e comparação [CONCLUÍDA]

- [x] Oráculo **matemático independente CPU** por operação e
  interface de candidato mock; o baseline completo **Rust V0
  com checkpoint original** permanece validado na CI separada.
- [x] Verificar shape, dtype, layout, finitude, seed, identidade de
  entrada/modelo, backend realmente executado, `max_abs`,
  `relative_L2` e ordem de patches/CLS.
- [x] Rejeitar explicitamente valores alterados, tokens permutados,
  NaN/Inf, incompatibilidades de shape e fallback GPU→CPU.

### 2.C — Registro espacial real ORCA [CONCLUÍDA]

- [x] Reutilizar o pré-processador Rust V0 para RGB
  **512→592 (CatmullRom)→crop 518** e aplicar a mesma geometria
  à máscara com **nearest-neighbor**, preservando 0/255.
- [x] Gerar **somente métricas** sobre máscara derivada em memória:
  grid `37×37` com patch 14, fração 255 por patch, CLS excluído.
- [x] Medir cobertura preservada/perdida após o crop real,
  mantendo o 8,78% como estimativa da origem, **não** limite clínico.
- [x] Detectar par trocado, crop deslocado, nova classe indevida,
  grade transposta, troca de patches e conflito de split/identidade.
- [x] Restringir coordenadas à imagem TMA 512×512; WSI x/y,
  escala e µm/px permanecem `null` sem metadados confiáveis.

### 2.D — CI, relatórios e regressões [CONCLUÍDA]

- [x] Manter o workflow original de auditoria dos 400 PNGs
  publicando **somente JSON agregado**, nunca novas imagens.
- [x] Integrar suíte CPU de fixtures e **testes positivos/negativos**
  e execução de cobertura de **todos os 200 pares ORCA**.
- [x] Gerar relatórios JSON por caso em `results/` (ignorado pelo Git)
  com SHA-256, classes 0/255, affine, cobertura e motivo de falha;
  publicar na CI apenas resumo agregado.
- [x] Preservar a paridade pesada V0 do checkpoint oficial em
  workflow separado; nenhuma inferência clínica/GPU é alegada.

**Gate de aceite:** oráculo e mock-identidade passam; valores
corrompidos, máscara errada, split incompatível, crop divergente,
classe inválida e ordem espacial alterada são detectados.
O resultado é **instrumentação de testes**, não um segmentador ou
diagnóstico de OSCC. Direitos do dataset e semântica clínica ainda
não confirmados são declarados e acompanhados na Fase 5.


## Fase 3 — Adaptadores e injeção experimental [CONCLUÍDA]

**Objetivo:** fornecer contratos de capacidade, registro de duas
configurações mock distintas e seleção de implementações por operador,
sem baixar novos pesos nem desenvolver modelos/algoritmos científicos.
[Especificação e critérios de aceite](docs/phase3-adapters.md).

- [x] Estender a trait `ModelAdapter` com `capabilities()`: patch size,
  CLS, register tokens, token ordering, grade, dimensão oculta, FP32,
  layout, device, ID de modelo/checkpoint e revisão do preprocess.
- [x] Registrar `mock-vit-p14-cls-v1` e
  `mock-vit-p16-registers-v1`, além da referência real
  `facebook/dinov2-base` **sem executar outro backbone real**;
  produzir features e entradas **numéricas**, não novas imagens.
- [x] Implementar `AblationRouter` e slots por operação para
  `baseline`, `mock_identity` e `mock_corrupt_first`, com
  `ablation_id`, revisão do código e
  **`unsupported → error`, sem GPU→CPU oculto**.
- [x] Confirmar a mesma fixture de GEMM/residual em dois adapters
  com mesmas dimensões de operador; detectar candidatos corrompidos,
  e recusar dimensões incompatíveis, mixes de registers/patches,
  token ordering incorreto e equivalência espacial indevida.
- [x] Versionar `preprocess-profiles.json` e `phase3-adapters.json`,
  mantendo V0 fixo em 592→518, patch 14, grid 37×37,
  checkpoint original `f9e44c81…`; integrar testes Rust,
  Python e CI especializada com relatório agregado.

**Gate:** adapter mock + candidato identidade passam; corrupção,
adapter desconhecido, slot ausente, mismatch, alteração V0 e falso
CUDA **falham explicitamente**. São apenas contratos de
instrumentação; não significam inferência real em um segundo modelo,
execução CUDA ou qualidade clínica.

## Fase 4 — Benchmark e perfis CPU/GPU [CONCLUÍDA COMO INFRAESTRUTURA]

**Objetivo:** oferecer comparador A/B mensurável, reproduzível e
auditável, **sem** afirmar que a GPU foi executada ou que um algoritmo
de pesquisa ficou mais rápido. [Especificação](docs/phase4-benchmarks.md).

- [x] Harness com **warmup mínimo de 3**, sincronização explícita
  na GPU opcional, repetição mínima de 7 pares, p50/p95,
  desvio-padrão, IQR, memória de pico e **tempos CUDA por
  eventos reais** separados em H2D/kernel/D2H. Não reportar
  GPU a partir de temporizador CPU.
- [x] Perfis JSON com batch, FP32, tokens, tamanho de tile,
  workers CPU **1/2/4/6/8**, seed e limite de recursos; fixture
  CPU de checksum/sleep e profile GPU local opcional.
- [x] Planejamento A/B **pareado, intercalado AB/BA com seed**,
  intervalos bootstrap 95%, mediana A/B e sinal
  `faster/slower/inconclusive`; resultados sintéticos nunca
  são divulgados como speedup científico.
- [x] Harness de benchmark **CPU de verdade** validado na
  GitHub Actions; instrumentador CUDA opcional pronto para
  ser usado **somente na workstation com NVIDIA**, sem
  fallback e sem afirmar `gpu-verified` antecipadamente.
- [x] Schema, parser e testes negativos para relatório
  adulterado, OOM, falha de execução, driver ausente,
  warmup/repetições insuficientes, sincronização/transferência
  faltantes e declaração falsa de eventos CUDA. Duas funções
  matemáticas temporizadas de forma controlada validam
  detecção de ganho e queda.

**Gate:** os mocks de tempo conhecidos demonstram
comparação A/B positiva e negativa, relatórios incompletos
são rejeitados, e nenhuma execução GPU é simulada. O
**teste local real da RTX 5070 Ti continua como validação
operacional externa pendente**, com procedimento pronto em
`scripts/v4-gpu-benchmark.sh`. Esta fase conclui
instrumentação, não medições científicas de inferência.

## Fase 5 — Proveniência e integridade ORCA [CONCLUÍDA COMO INFRAESTRUTURA]

**Objetivo:** garantir origem rastreável, isolamento de casos e
transformações declaradas sobre os pares ORCA já existentes,
sem atribuir significado clínico ou WSI físico sem evidência.
[Relatório técnico](docs/phase5-provenance.md).

- [x] Implementar política de grupos **TCGA case/slide/core**,
  preservando os splits originais e verificando em CI os **101
  grupos de caso/lâmina** sem interseção, duplicatas byte a byte
  e derivações declaradas atravessando splits. Cópias visuais não
  declaradas continuam uma limitação explicitamente registrada.
- [x] Validar o manifest SHA-256 e a variante **binária 0/255**
  realmente presente, distinguindo-a da máscara **de três classes
  descrita na publicação original**; manter a origem da
  binarização e mapeamento clínico como **não verificados**.
- [x] Definir no schema e validador os campos de WSI `x/y`,
  nível, magnificação e `micrometers_per_pixel` como
  explicitamente `null` até existir evidência verificável;
  nunca inferir escala física de 512×512.
- [x] Confrontar o [site oficial ORCA](https://sites.google.com/unibas.it/orca/home)
  com o [artigo de origem](https://www.mdpi.com/2076-3417/10/22/8285);
  registrar citação, finalidade educacional e **ausência de
  licença de redistribuição comprovada**. Decisão operacional:
  **não criar/distribuir cópias novas**; os PNGs já commitados
  não são movidos, removidos ou republicados automaticamente.
- [x] Registrar grafo imutável de proveniência para imagens/máscaras
  originais e derivados **apenas numéricos**: SHA-256, parent,
  split, geometria, crop 512→592→518, grade 37×37 e
  digest das métricas. Rejeitar órfãos, adulterações e
  troca de casos, transformações ou origens.
- [x] Versionar schemas para lineage, métricas técnicas e
  relatório agregado; testar rejeição de rótulos clínicos
  inventados, métricas de diagnóstico, falsos direitos
  e resultados de GPU não executados. Executar auditoria
  dos 200 pares na CI e publicar **somente resumo agregado**.

**Gate técnico:** auditoria de 200 pares, 200 derivados numéricos
e testes negativos passam; splits, hashes e proveniência
espacial são verificáveis. **Pendências documentais externas:**
licença efetiva de redistribuição, história da variante binária,
identidade clínica independente e coordenadas originais WSI.
Nenhuma delas é presumida como resolvida para fechar
a infraestrutura de validação.

## Fase 6 — Registro e reprodutibilidade de experimentos [CONCLUÍDA COMO INFRAESTRUTURA]

**Objetivo:** registrar e comparar experimentos de modo verificável sem
transformar tempos de CI em ganhos científicos, sem alegar GPU executada
e sem exportar novas imagens/máscaras ORCA.
[Contrato e comandos](docs/phase6-reproducibility.md).

- [x] Manifest de execução endereçado por SHA-256 contendo Git SHA,
  kernel smoke revision, identificador de modelo/checkpoint, hashes SHA-256
  das configurações/fixtures e source tree ORCA, seed, plataforma,
  ferramenta Rust e metadados de GPU/driver/CUDA quando efetivamente aferidos.
  **Hash de bytes de pesos permanece null sem pesos conferidos.**
- [x] CLI `scripts/phase6_registry.py collect/compare` para registrar
  e comparar `CPU-CI`, `GPU-local` ou `source-only`, exigindo eventos
  CUDA reais para afirmar execução GPU.
- [x] Relatórios JSON imutáveis por digest e projeções CSV e Markdown,
  contendo somente informações técnicas agregadas, sem identificadores de
  casos, arquivos PNG, pesos ou máscaras derivados.
- [x] Gates de identidade de entradas, seed, corretude, profile, estado
  da execução e proveniência; variações de latência **não** causam
  falso negativo na CI.
- [x] Preservar causas sanitizadas para `failed`, `oom` e `excluded`;
  testes negativos para falsificação de GPU, proveniência, sucesso e hash.
- [x] CI dedicada executa o benchmark CPU real de infraestrutura,
  registra duas execuções equivalentes, compara e publica somente metadados:
  [Actions](https://github.com/jhserodio/exploring-vit-algorithms-improvments/actions/runs/47695801489).

**Gate:** CI Phase 6 concluída com sucesso, contratos e repetição dos
mesmos inputs de operador aferidos. Os 200 pares ORCA permanecem
identificados via manifest/locks, sem gerar ou redistribuir imagens;
a execução física na RTX 5070 Ti e o digest de pesos reais não são
afirmados. Implementação científica permanece para branches futuras.

## Fase 7 — Prontidão da sandbox [CONCLUÍDA COMO INFRAESTRUTURA]

**Objetivo:** integrar o ambiente, os operadores mock e os gates das fases
anteriores em um fluxo de entrada para **futuras branches científicas**,
sem desenvolver algoritmos de pesquisa nesta branch.
[Runbook, comandos e checklist](docs/phase7-readiness.md).

- [x] `make preflight`, `make test`, `make smoke-gpu` e
  `make bench`, documentando prerequisitos e a diferença entre
  execução CPU, compilação CUDA e execução real no host NVIDIA.
- [x] Runbook Fedora/RTX 5070 Ti: driver, compute capability sm_120,
  Docker/NVIDIA Container Toolkit, SELinux e captura **local** dos
  logs CUDA dos probes, eventos e tempos H2D/kernel/D2H,
  sem simular GPU nem exportar dados privados.
- [x] Pipeline end-to-end `scripts/phase7_pipeline.py`:
  baseline GEMM numérico, plugin `mock_identity` aprovado,
  `mock_corrupt_first` rejeitado, benchmark real de
  instrumentação CPU e dois registros imutáveis com comparação
  de identidade/corretude SHA-256. **O tempo medido é do
  checksum/sleep smoke, não do GEMM nem de DINOv2.**
- [x] CI CPU completa (88 testes Python incluindo Fase 7,
  Rust CPU, Rustfmt, Clippy, preflight, Compose, benchmark)
  e CI de **compilação** CUDA 13.3; ambos os jobs aprovados
  na [execução de aceite](https://github.com/jhserodio/exploring-vit-algorithms-improvments/actions/runs/47696183595).
- [x] Checklist para branch científica: hipótese, modelos/fixtures
  e pesos pinados, isolamento ORCA, baseline e oracle, tests,
  métricas A/B comparáveis, registros de exclusões/OOM,
  sem inferência clínica presumida.

**Gate:** o CI passou com ambos os plugins mock, prova negativa e
integração até relatório/registry sem reconfiguração do host.
A sandbox está **experiment-ready como infraestrutura**.
O kernel CUDA foi compilado em CI **sem GPU real** e o smoke na
RTX 5070 Ti continua pendente como validação operacional local.
O projeto não afirma ganhos de algoritmo, qualidade clínica ou
forward DINOv2 completo em CUDA.

## Revisão 3-R a 7-R — Prontidão algorítmica [PLANEJADA, NÃO IMPLEMENTADA]

**Origem:** auditoria integral das fases 3–7 em 2026-12-06. O
[plano técnico detalhado](docs/roadmap-refactor-3-7.md) especifica
tarefas, dependências, riscos e a [matriz R3-01..R7-03](docs/roadmap-refactor-3-7.md#7-matriz-de-testes-planejados).

**Regra fundamental:** preservar literalmente os contratos V0/F1/F2
já concluídos. A conclusão histórica F3–F7 refere-se à **sandbox de
mocks e instrumentação**, não demonstra que o DINOv2 real execute
kernels candidatos intercambiáveis. `algorithm-experiment-ready`
é um **novo estado**, ainda não atingido.

### Fase 3-R — Despacho no DINOv2 real [P0; ABERTA]

- [ ] **3-R.1:** versionar `ExperimentSpec`/`ExperimentRunner`, separar
  `ModelAdapter` de `OperationBackend` e declarar capacidades verificadas.
- [ ] **3-R.2:** evoluir registry Python/Rust de mocks para referência
  DINOv2 real sem perder validação CLS/registers, shapes e tokens espaciais.
- [ ] **3-R.3:** injetar reference, identity-wrapper e corrupt-first **no
  forward real**, selecionáveis por operador e bloco, sem alterar V0.
- [ ] **3-R.4:** especificar QKV/ScaledDotProductAttention, máscaras,
  head dimensions, LayerNorm epsilon, GELU e LayerScale; preservar F1.
- [ ] **3-R.5:** implementar trace opt-in de operação e hidden state
  por camada, com saída somente de metadados agregados em CI.
- [ ] **3-R.6:** CI: referência/identidade/corrupção em checkpoint real,
  parity HF CLS+patches+CHW, negativos e regressão integral F2.

**Gate:** R3-01..R3-09; não exigir novo algoritmo otimizado,
treinamento, segmentação ou forward CUDA completo.

### Fase 4-R — Benchmarks de trabalho real [P0/P1; ABERTA]

- [ ] **4-R.1:** instrumentar operação despachada, bloco e forward
  efetivamente executados, distinguindo preprocess/H2D/kernel/D2H.
- [ ] **4-R.2:** perfis de workload com shapes reais,
  pesos/inputs fixos, dimensão de batch suportada e backend verificado.
- [ ] **4-R.3:** correção antes da medição; AB/BA e bootstrap
  preservados; JIT/cold start reportado separadamente.
- [ ] **4-R.4:** negativos para work diferente, false device,
  input drift, OOM e regressões numéricas.

**Gate:** R4-01..R4-03; sleep/checksum e add/mul GPU atuais
continuam etiquetados como instrumentação, não ganho científico.

### Fase 5-R — Ligação ORCA→métrica [P1; ABERTA]

- [ ] **5-R.1:** associar hashes de ORCA/F2, crop, grade, split
  e origem ao experimento, preservando 400 PNGs inalterados.
- [ ] **5-R.2:** validar proveniência e métricas de operação em
  schema próprio, separado de cobertura binária 0/255.
- [ ] **5-R.3:** respeitar labels clínicos não confirmados,
  WSI/µm/px nulos e direitos de redistribuição desconhecidos.
- [ ] **5-R.4:** impedir tuning em `testing` e vazamento de
  derivados/grupos entre splits.

**Gate:** R5-01..R5-02 e testes originais F2/F5; nada declara
qualidade de reconhecimento/segmentação de OSCC antecipadamente.

### Fase 6-R — Manifest de execuções reais [P1; ABERTA]

- [ ] **6-R.1:** schema v2 compatível com v1 incluindo
  hipótese, operador, camada, implementação, código, checkpoint real.
- [ ] **6-R.2:** dois benchmarks/forwards independentes por comparação,
  não duas serializações de um `report` único.
- [ ] **6-R.3:** gates separados para integridade, corretude
  numérica e tempo estatístico; suportar aproximações declaradas.
- [ ] **6-R.4:** JSON/CSV/Markdown content-addressed, sem publicar
  imagens/máscaras/IDs TCGA; falhas/OOM/exclusões preservadas.

**Gate:** R6-01..R6-02; variação de tempo não reprova CI por si.

### Fase 7-R — Aceite com modelo e checkpoint reais [P0/P1; ABERTA]

- [ ] **7-R.1:** preservar os comandos atuais e acrescentar aceite
  CPU com o checkpoint V0 (separado da suíte rápida sem pesos).
- [ ] **7-R.2:** E2E ORCA original→preprocess V0→DINOv2 real→
  operador selecionado→CLS/patches→medição→registro.
- [ ] **7-R.3:** identidade passa e corrupção em uma camada
  real é detectada, ambas com prova do backend escolhido.
- [ ] **7-R.4:** CI de PR com gatilhos para dispatcher/backend;
  parity V0, auditoria F2, source-build CUDA e testes negativos.
- [ ] **7-R.5:** checklist para novas hipóteses e runbook GPU
  mantém `source-ready` distinto de `gpu-verified`.

**Gate:** R7-01..R7-03; somente então declarar
`algorithm-experiment-ready`. CUDA físico na RTX permanece
validação local separada, nunca inferida da compilação da CI.

**Ordem obrigatória:** F3-R (contrato→despacho→paridade) →
F4-R (medição) → F5-R/F6-R (proveniência/registry) →
F7-R (aceite). F5 técnica histórica continua concluída.

**Escopo original da revisão documental:** especificação
e testes automáticos de consistência desta revisão. Todas as
caixas **3-R..7-R permanecem desmarcadas**, porque a implementação
pertence às próximas etapas da sandbox.

## Evidências e estados

- `source-ready`: estrutura, dependências e código CUDA compilaram.
- `sandbox-config-ready`: mais preflight offline, testes de contrato,
  scripts e Compose validados; pode encerrar Fase 1.
- `gpu-verified`: smoke executado na RTX 5070 Ti com logs reais;
  **não presumir que ocorreu**.
- `sandbox-ready` (anteriormente chamado `experiment-ready`): pipeline de mocks, configuração e relatórios concluídos.
- `algorithm-experiment-ready`: pendente até despacho de candidatos no forward real, medição e gates 3-R..7-R.

A CI do projeto publica apenas evidências de testes e infraestrutura. O
resultado de V0 não autoriza afirmações sobre detecção de câncer ou
execução CUDA do forward.
