# ViT Research Sandbox — Rust / CUDA

Sandbox de pesquisa para comparar algoritmos e operadores em **Vision Transformers (ViT)**, com aplicação futura em imagens histopatológicas de carcinoma espinocelular oral (**OSCC**).

O baseline é o **DINOv2 Base em Rust/CPU FP32**, validado numericamente contra Hugging Face. A infraestrutura utiliza o acervo ORCA já existente, testes de contratos, benchmarks de instrumentação e registro reprodutível.

> **Estado:** V0 e fases 1–7 concluídas **como infraestrutura**. O despacho de operadores alternativos dentro do forward real do DINOv2, a inferência CUDA do modelo completo e a avaliação clínica ainda não foram implementados.

## Estrutura operacional

| Caminho | Função |
| --- | --- |
| `motor_inferencia/` | Referência DINOv2 CPU, pré-processamento e contratos |
| `cuda-kernels/` | Smoke tests de CUDA Rust/cuTile, não forward completo |
| `ORCA_512x512/` | 200 pares originais de imagem e máscara; usados sem modificação |
| `experiments/` | Manifests SHA-256, source lock, schemas e fixtures numéricas |
| `scripts/` | Oráculos, validações, CLI, benchmarks e registro de execução |
| `.github/workflows/` | CI CPU, integridade ORCA, testes e compilação CUDA |

Os resultados ficam em `results/` e os pesos de modelo em `models/`, ambos ignorados pelo Git.

## Pré-requisitos e execução

Requer **Rust 1.100.0**, Python **3.11+**, Git e `jsonschema==4.23.0`. Para `make preflight`, tenha Docker Compose; para a execução GPU, driver NVIDIA e toolkit compatível.

```bash
python3 -m pip install jsonschema==4.23.0
cp .env.example .env

make preflight   # Contratos de ambiente e Compose, sem GPU
make test        # Testes Python/Rust, rustfmt e Clippy
make bench       # Benchmark CPU e integração mock F3–F7
```

A versão CPU também pode ser executada no container:

```bash
docker compose run --build --rm vit-cpu
```

### Integridade e geometria ORCA

As 200 imagens RGB 512×512 possuem 200 máscaras com valores **0/255**. Os pares são separados em 100 registros `training` e 100 `testing`, com grupos TCGA inferidos a partir dos nomes dos arquivos. A versão binária **não possui semântica clínica comprovada**. O pipeline V0 transforma 512→592 px (CatmullRom), recorta 518 px, preserva a máscara com nearest-neighbor e produz grade de patches **37×37**.

```bash
python3 scripts/phase2_cli.py verify --manifest experiments/fixtures/orca-manifest.json
python3 scripts/phase2_cli.py report \
  --manifest experiments/fixtures/orca-manifest.json \
  --output results/phase2/spatial-summary.json
python3 scripts/phase5_provenance.py \
  --summary results/phase5/summary.json \
  --lineage results/phase5/lineage.json
```

### Referência DINOv2

Com 518×518 pixels e patches 14×14, o DINOv2 Base retorna CLS `[1,768]`, tokens espaciais `[1,1369,768]` e mapa `[1,768,37,37]`. Para reproduzir a verificação independente com o checkpoint real, utilize `scripts/fetch_dinov2_checkpoint.py` e `scripts/compare_dinov2_reference.py`, com as dependências indicadas no [relatório V0](https://github.com/jhserodio/exploring-vit-algorithms-improvments/blob/relatorio-ic/relatorio/fases/00-v0-referencia.md).

### GPU local

```bash
# Requer NVIDIA Container Toolkit e hardware compatível:
docker compose --profile gpu run --build --rm vit-gpu

# Validação local, que falha se GPU/runtime não estiver disponível:
make smoke-gpu
```

A compilação CUDA 13.3 na CI comprova somente `source-ready`, **não** execução na RTX 5070 Ti. Probes de residual, softmax, GEMM e cópias CUDA não são benchmarks de uma implementação otimizada do DINOv2.

## Relatório de desenvolvimento e documentação

Os documentos de apoio foram **arquivados na branch [`relatorio-ic`](https://github.com/jhserodio/exploring-vit-algorithms-improvments/tree/relatorio-ic)** para manter a `main` concentrada em código, dados, configurações, testes e execução.

- [Índice do relatório e capítulos V0 / fases 1–7](https://github.com/jhserodio/exploring-vit-algorithms-improvments/blob/relatorio-ic/relatorio/README.md)
- [Roadmap completo e tarefas 3-R a 7-R](https://github.com/jhserodio/exploring-vit-algorithms-improvments/blob/relatorio-ic/roadmap.md)
- [Checklist de testes e entregas](https://github.com/jhserodio/exploring-vit-algorithms-improvments/blob/relatorio-ic/test-checklist-roadmap.md)
- [Plano de refatoração e critérios científicos pendentes](https://github.com/jhserodio/exploring-vit-algorithms-improvments/blob/relatorio-ic/docs/roadmap-refactor-3-7.md)
- [Proveniência e limites de redistribuição ORCA](https://github.com/jhserodio/exploring-vit-algorithms-improvments/blob/relatorio-ic/docs/orca-source-policy.md)

**Limites:** não foram confirmados a licença para redistribuir a variante binária, o significado clínico das classes 0/255 nem a localização física WSI. Nenhuma imagem/máscara nova é gerada ou republicada pela sandbox.
