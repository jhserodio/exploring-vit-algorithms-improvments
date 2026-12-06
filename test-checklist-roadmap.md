# Checklist operacional da sandbox

**Fonte de verdade:** [roadmap.md](roadmap.md). As fases V0 e 1–7
concluíram a infraestrutura de configuração, testes, benchmarks e
interfaces; algoritmos de pesquisa continuam fora do escopo implementado.

## V0 — referência numérica [CONCLUÍDA]

- [x] CPU Rust DINOv2 Base, CLS e grid 37×37 validados contra pesos reais.
- [x] Paridade Hugging Face dos 1.370 tokens, valores e layout CHW:
  [evidência](docs/v0-validation.md).

## Fase 1 — ambiente/configuração [CONCLUÍDA]

- [x] Imagens CPU/GPU, perfis Compose e lockfiles separados;
  Rust 1.100.0 fixado e build de imagem CPU integrado à CI.
- [x] Kernel smoke sources de residual, softmax e GEMM para verificar CUDA Rust.
- [x] CUDA 13.3 `cargo check --locked` em CI independente de GPU.
- [x] Contratos CPU de tensor/device + 17 testes Rust.
- [x] Preflight offline, testes de configuração e sintaxe shell.
- [x] Scripts para registrar ambiente e GPU local sem fallback.
- [x] Proteção de dados em `.gitignore`, documentação dos containers.
- [x] Evidências: [CI CPU/preflight](https://github.com/jhserodio/exploring-vit-algorithms-improvments/actions/runs/45262400561) e [CUDA-source](https://github.com/jhserodio/exploring-vit-algorithms-improvments/actions/runs/45262400586).

**Verificação externa ainda pendente:** rodar os probes na RTX 5070 Ti
e guardar os resultados. Não é evidência de algoritmo otimizado
nem de inferência do modelo completo. [Fase 1](PHASE1.md).

## Fase 2 — ORCA e harness [CONCLUÍDA]

- [x] Verificar 400 PNGs e 200 pares, 100/100 por split,
  101 IDs TCGA, máscaras binárias **0/255**, sem overlaps.
- [x] Medir perda geométrica aproximada de pixels 255
  no crop V0: **8,78%**, com 59/200 máscaras acima de 10%.
- [x] Documentar origem ORCA, citação e **status não confirmado**
  dos direitos de redistribuição/mapeamento clínico.
  [Política](docs/orca-source-policy.md); verificação
  externa continua na **Fase 5**.
- [x] Congelar [manifest SHA-256 de 200 pares](experiments/fixtures/orca-manifest.json),
  schema JSON e Git tree source lock.
- [x] Implementar oráculos matemáticos CPU,
  `CandidateExecutor` mocks e comparador numérico estrito.
- [x] Executar em Rust o preprocess RGB V0 e o resize
  nearest da máscara 0/255 com grade **37×37**.
- [x] Testar adversarialmente hash, labels, máscara errada,
  crop deslocado, split, NaN, fallback e patches trocados.
- [x] Validar todos os 200 pares, relatórios JSON por caso
  em `results/` e CI com **somente metadados agregados**.
- [x] Preservar paridade V0 independente do harness.

[Especificação e comandos](docs/phase2-test-harness.md) ·
[Auditoria do acervo](docs/orca-dataset-audit.md).


## Fase 3 — adaptadores e injeção [CONCLUÍDA]

- [x] Contrato Rust `ModelAdapter::capabilities` com CLS, registers,
  grid, patch, token order, dtype, preprocess e checkpoint ID.
- [x] Dois adaptadores mock e referência V0 fixa, sem novos backbones.
- [x] `AblationRouter` com `baseline`/`identity`/`corrupt`,
  identificação de versão e política unsupported→error.
- [x] Testes de mesma fixture de operador, incompatibilidade
  espacial, token order e rejeição de CUDA→CPU fallback.
- [x] Configurações JSON versionadas e CI Rust/Python de conformance.

[Especificação Fase 3](docs/phase3-adapters.md).

## Fase 4 — benchmark e perfis CPU/GPU [CONCLUÍDA COMO INFRAESTRUTURA]

- [x] Benchmark A/B com warmup, repetições, AB/BA pareado
  e bootstrap 95%, p50/p95, variância e IQR.
- [x] Perfis versionados de batch/FP32/tokens/tiles/workers
  1/2/4/6/8, seed e recurso CPU.
- [x] Medição CPU real e código opcional de eventos CUDA
  com sincronização, H2D/kernel/D2H e memória de pico.
- [x] Relatórios JSON + schema e validação contra
  OOM/driver ausente, fake CUDA, warmup e stats forjadas.
- [x] CI CPU com duas funções mock de tempo conhecido,
  sem declarar ganhos científicos.

**Pendente operacional externa:** executar no hardware NVIDIA
`bash scripts/v4-gpu-benchmark.sh`. A CI não confirma
performance da RTX 5070 Ti nem forward DINOv2 CUDA.
[Detalhes Fase 4](docs/phase4-benchmarks.md).

## Fase 5 — proveniência e integridade do ORCA [CONCLUÍDA COMO INFRAESTRUTURA]

- [x] Grupos de caso/lâmina TCGA, core e split original
  protegidos contra vazamento e duplicata exata.
- [x] Manifest binário 0/255 e fonte TCGA/ORCA auditados
  sem converter pixels em rótulos clínicos comprovados.
- [x] Schema WSI físico com x/y/level/magnificação/µm/px
  como `null` até haver proveniência real.
- [x] Site e artigo de origem revisados; direito de
  redistribuição **não confirmado** e política
  **não criar/distribuir cópias novas** registrada.
- [x] Grafo de linhagem e digest de métricas 37×37
  de 200 máscaras reais; testes de derivações
  inválidas, crop, hashes e splits.
- [x] Schemas e CI de métricas/relatório agregado
  sem imagens, IDs individuais ou alegações clínicas.

**Pendências externas mantidas:** autorização de redistribuição,
história de binarização e coordenadas WSI; não bloquear a
instrumentação nem fingir comprovação.
[Especificação](docs/phase5-provenance.md).

## Fases 6–7 — Registro e prontidão mock [CONCLUÍDAS COMO INFRAESTRUTURA]

- [x] Fase 6: execução metadata-only, identidade de inputs, JSON SHA-256,
  comparação, falhas/OOM/exclusões e relatórios CSV/Markdown.
- [x] Fase 7: `make preflight/test/bench/smoke-gpu`, pipeline de
  identidade/corrupção de GEMM mock, benchmark CPU e registro.
- [x] CI de testes CPU/Rust e source-build CUDA aprovada:
  [evidência](https://github.com/jhserodio/exploring-vit-algorithms-improvments/actions/runs/47696183595).

**Limitação:** identidade e corrupção são mock; benchmark mede
checksum/sleep, não inferência real ou novo algoritmo.

## Fases 3-R..7-R — Prontidão algorítmica [ABERTAS]

Ver [auditoria e plano detalhados](docs/roadmap-refactor-3-7.md) e
[roadmap atualizado](roadmap.md).

- [ ] 3-R: operação selecionável **dentro** do forward DINOv2 real,
  com identidade/corrupção e paridade V0/HF.
- [ ] 4-R: benchmark da operação/bloco/forward efetivamente medidos;
  corretude antes de latência.
- [ ] 5-R: proveniência entrada ORCA→feature/medição, sem criar
  máscaras nem inventar significado clínico.
- [ ] 6-R: manifesto de operador/candidato/checkpoint e
  **duas execuções independentes**.
- [ ] 7-R: aceite end-to-end DINOv2 real, mantendo testes
  mock rápidos, CUDA-source e comandos operacionais.

**Trabalho futuro, não concluído:** implementação dos itens
3-R..7-R, forward CUDA completo, algoritmos otimizados, novos
backbones reais, treinamento e resultados de qualidade OSCC.
