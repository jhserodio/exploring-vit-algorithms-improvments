# ViT Research Sandbox — Rust, CUDA e histopatologia

> **Arquivo de pesquisa (`relatorio-ic`):** os relatos por etapa, roadmap,
> checklist e documentos de apoio estão disponíveis no
> **[relatório técnico completo](relatorio/README.md)**.
> O código operacional mantido está na branch [`main`](https://github.com/jhserodio/exploring-vit-algorithms-improvments/tree/main).

Ambiente de pesquisa para estudar **otimizações matemáticas e computacionais em
Vision Transformers (ViT)**, com foco futuro em análise de imagens
histopatológicas de carcinoma espinocelular oral (**OSCC**).

A referência é o **DINOv2 Base** com inferência independente em Rust/CPU.
A infraestrutura de testes utiliza imagens e máscaras já existentes no
acervo ORCA, além de fixtures **numéricas** para validar operadores, contratos
e regressões.

> **Estado:** a infraestrutura de sandbox (V0 e fases 1–7) está concluída.
> A integração de operadores candidatos no **forward real** do DINOv2, a
> execução CUDA do modelo completo e a avaliação clínica de OSCC **não**
> estão implementadas. Veja o [roadmap](roadmap.md) e o
> [plano de refatoração 3-R a 7-R](docs/roadmap-refactor-3-7.md).

## Entregas

| Etapa | Resultado validado | Limite |
| --- | --- | --- |
| **V0 — Modelo de referência** | DINOv2 Base FP32, checkpoint fixado, CLS e 1.369 patches em grade 37×37; paridade Rust ↔ Hugging Face | CPU, não diagnóstico |
| **Fase 1 — Ambiente** | Rust 1.100.0, CUDA 13.3, `cutile 0.5.0`, Docker CPU/GPU, contratos e smoke tests | CUDA compilado em CI; GPU física não verificada |
| **Fase 2 — Harness ORCA** | 200 pares RGB/máscara de 512×512, manifest SHA-256, oráculos numéricos e regressões espaciais | Sem novas imagens, máscaras ou rótulos |
| **Fase 3 — Adaptadores** | `ModelAdapter`, capacidades, dois modelos mock e `AblationRouter` para fixtures | Ainda não injeta operações no forward real |
| **Fase 4 — Benchmark** | A/B pareado, warmup, p50/p95, bootstrap, relatórios CPU e instrumentação CUDA opcional | CPU mede checksum/sleep; CUDA smoke não mede DINOv2 |
| **Fase 5 — Proveniência** | Integridade de origem, separação de casos, lineage e schemas de métricas técnicas | Sem validação clínica das máscaras binárias |
| **Fase 6 — Registro** | Manifests endereçados por SHA-256, comparação e relatórios JSON/CSV/Markdown | Não comprova dois forwards independentes |
| **Fase 7 — Integração** | Comandos `make`, pipeline de mocks, testes negativos e CI CPU/CUDA-source | E2E de instrumentação, não de inferência real |

Os itens acima estão concluídos **dentro de seus escopos originais**. A
[revisão 3-R a 7-R](docs/roadmap-refactor-3-7.md) define critérios adicionais
para tornar o ambiente pronto para experimentos com algoritmos substituíveis.

## Organização

| Caminho | Finalidade |
| --- | --- |
| `motor_inferencia/` | DINOv2 FP32 em Rust/CPU, pré-processamento, features espaciais e contratos |
| `cuda-kernels/` | Kernels de smoke em CUDA Rust, separados da inferência do modelo |
| `ORCA_512x512/` | Imagens e máscaras originais existentes; somente leitura nos testes |
| `experiments/` | Configurações, fixtures numéricas, schemas, manifest e locks |
| `scripts/` | Auditoria, oráculos, benchmarks, registro e testes |
| `docs/` | Evidências, especificações, limitações e próximos passos |
| `.github/workflows/` | CI, incluindo verificação de dados, CPU e compilação CUDA |

## Início rápido

**Pré-requisitos:** Python 3.11+, Git e Rust/Cargo 1.100.0.
O `make preflight` também exige Docker com Compose. Os comandos CPU não
exigem NVIDIA. O `make test` utiliza `jsonschema==4.23.0`.

Na raiz do repositório:

```bash
python3 -m pip install jsonschema==4.23.0
cp .env.example .env

make preflight    # configuração, sem execução de GPU
make test         # Python + Rust, rustfmt e Clippy
make bench        # benchmark CPU e integração com mocks
```

Os resultados são gravados em `results/`, ignorado pelo Git. Os pesos
são armazenados localmente em `models/`, também ignorado pelo Git.

Para verificar os scripts Bash independentemente:

```bash
for script in scripts/*.sh; do bash -n "$script"; done
```

### Validar o acervo ORCA

```bash
python3 scripts/phase2_cli.py verify \
  --manifest experiments/fixtures/orca-manifest.json

python3 scripts/phase2_cli.py report \
  --manifest experiments/fixtures/orca-manifest.json \
  --output results/phase2/spatial-summary.json

python3 scripts/phase5_provenance.py \
  --summary results/phase5/summary.json \
  --lineage results/phase5/lineage.json
```

A origem dos arquivos é controlada por manifest e Git tree lock. São **200
pares existentes** (100 em `training`, 100 em `testing`) e **101 grupos de
caso TCGA inferidos dos nomes dos arquivos**, sem cruzamento entre os splits
nessa verificação. Não há comprovação independente de identidade clínica.

O pré-processamento de referência usa **512→592 px (CatmullRom), crop central
518 px e patches de 14 px**; máscaras são transformadas somente em memória,
com nearest-neighbor. As máscaras disponíveis contêm intensidades **0/255**,
cujo significado clínico binário não está independentemente confirmado.
A perda geométrica estimada no crop é de aproximadamente **8,78% dos pixels
255**, não uma medida de desempenho diagnóstico.

### Containers e GPU local

```bash
docker compose run --build --rm vit-cpu

# Exige driver NVIDIA e NVIDIA Container Toolkit no host:
docker compose --profile gpu run --build --rm vit-gpu

# Alternativa de validação local, com coleta de evidências:
make smoke-gpu
```

A `RTX 5070 Ti` é o hardware-alvo, mas **compilar código CUDA na CI não
demonstra execução física**. O smoke GPU valida operadores isolados e eventos
de medição, não o forward CUDA do DINOv2. No Fedora/SELinux, montagens `:z`
podem modificar labels de diretórios do host; utilize volumes dedicados.
Consulte o [runbook GPU](docs/phase7-readiness.md).

### Referência DINOv2

A versão V0 usa o checkpoint oficial fixado e produz:

- `CLS`: `[1,768]`
- `patch_tokens`: `[1,1369,768]`
- `spatial_map`: `[1,768,37,37]`

A [comparação CPU Rust ↔ Hugging Face foi validada com pesos
reais](docs/v0-validation.md), separadamente da CI rápida. Para reproduzir
o download e a paridade, siga [PHASE0.md](PHASE0.md).

## Próxima etapa de pesquisa

A fase **3-R**, ainda aberta, deve conectar `OperationBackend` à execução
real do DINOv2, permitindo selecionar operador e camada e validar candidatos
de identidade e corrupção. Depois, as fases **4-R a 7-R** devem medir a
operação efetivamente executada, preservar a proveniência e registrar
experimentos independentes.

**Estados não equivalentes:** `sandbox-ready` (mocks e contratos atuais),
`algorithm-experiment-ready` (pendente), `gpu-verified` (pendente até
execução local) e avaliação clínica (não realizada).

## Documentação

- [Roadmap e checklist de entregas](roadmap.md) · [Checklist operacional](test-checklist-roadmap.md)
- [Plano detalhado da refatoração 3-R a 7-R](docs/roadmap-refactor-3-7.md)
- [Referência V0](docs/v0-validation.md) · [Ambiente F1](docs/phase1-design.md) · [Harness F2](docs/phase2-test-harness.md)
- [Adaptadores F3](docs/phase3-adapters.md) · [Benchmark F4](docs/phase4-benchmarks.md) · [Proveniência F5](docs/phase5-provenance.md)
- [Registro F6](docs/phase6-reproducibility.md) · [Runbook F7](docs/phase7-readiness.md)
- [Política de origem e direitos do ORCA](docs/orca-source-policy.md)

**Limites:** não criar nem distribuir novos arquivos de imagem/máscara do
acervo. Direitos de redistribuição da variante disponível, correspondência
clínica dos rótulos e coordenadas físicas WSI permanecem não verificados.
O projeto não implementa, nesta etapa, um detector ou segmentador clínico.
