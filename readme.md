# ViT Research Sandbox — Rust / CUDA / Spatial Test Infrastructure

A **sandbox de desenvolvimento e testes** para estudos futuros de
otimizações algorítmicas em modelos visuais (ViT) com aplicação
planejada em histopatologia de OSCC.

**Escopo desta branch `feat/testing-background`:** ambiente,
configuração, interfaces, fixtures **numéricas** de teste, validação numérica,
reprodutibilidade, benchmark e CI. **Não** desenvolver nesta branch
novos algoritmos otimizados, treinamento de modelos, inferência
clínica ou avaliação real de câncer.

## Estado atual

- **V0: concluída.** Referência Rust/CPU do DINOv2 Base com CLS
  e grid 37×37 validada contra checkpoint oficial fixado:
  [relatório](docs/v0-validation.md).
- **Fase 1: ambiente configurado e encerrado.** Rust CPU e CUDA Rust em
  containers separados, dependências fixadas, contratos e
  probes de soma residual, softmax e GEMM; CI de compilação CUDA
  sem GPU e CI CPU. Rust 1.100.0 fixado em `rust-toolchain.toml`,
  imagens e workflows. [CI CPU](https://github.com/jhserodio/exploring-vit-algorithms-improvments/actions/runs/45262400561), [CUDA-source](https://github.com/jhserodio/exploring-vit-algorithms-improvments/actions/runs/45262400586);
  preflight e Compose documentados em [PHASE1.md](PHASE1.md).
- **Fase 2: harness de testes concluído.** Manifest SHA-256 congelado
  dos **200 pares ORCA**, comparadores matemáticos e espaciais,
  oráculos e mocks, registros de cobertura 37×37 e regressões
  negativas em CI. [Fase 2](docs/phase2-test-harness.md),
  [manifest](experiments/fixtures/orca-manifest.json),
  [proveniência](docs/orca-source-policy.md).
- **Fase 3: adaptadores e injeção concluídos.** Contratos
  `ModelAdapter::capabilities` em Rust, dois ViTs mock com
  configurações distintas, perfis de preprocessing versionados,
  roteamento `baseline/candidate` por operação e teste
  de incompatibilidades. [Fase 3](docs/phase3-adapters.md),
  [configurações](experiments/configs/phase3-adapters.json).
- **Fase 4: infraestrutura A/B concluída.** Perfis de carga,
  repetições AB/BA, p50/p95, intervalo bootstrap, comparador
  e relatório JSON; evento CUDA + H2D/D2H é **opcional
  e depende de GPU física**, ainda não executada localmente.
  [Fase 4](docs/phase4-benchmarks.md),
  [CI](.github/workflows/phase4-benchmarks.yml).
- **Fase 5: schemas e integridade ORCA concluídos.** Grafo de
  proveniência por imagem/máscara e métricas numéricas derivadas,
  política de isolamento de case/slide/core, hashes e splits,
  campos WSI desconhecidos, schemas técnicos e testes adversariais.
  [Fase 5](docs/phase5-provenance.md) e
  [CI](.github/workflows/phase5-provenance.yml).

`source-ready` e `sandbox-config-ready` não significam que
a RTX 5070 Ti já executou os kernels. O estado `gpu-verified`
exige execução no computador local, com os logs correspondentes.
O forward CUDA integral do modelo não faz parte desta branch.

## Ambiente e validação (não requer GPU)

```sh
python3 scripts/sandbox_preflight.py --json
python3 -m unittest discover -s scripts -p 'test_sandbox_preflight.py'
bash -n scripts/*.sh
docker compose --profile gpu config --quiet

cd motor_inferencia
cargo test --locked
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
```

`Dockerfile.cpu` é usado pelo serviço CPU e `Dockerfile` contém
CUDA 13.3 para o serviço GPU:

```sh
docker compose run --build --rm vit-cpu
# Somente com driver NVIDIA, toolkit/container runtime compatível:
docker compose --profile gpu run --build --rm vit-gpu
```

Use diretórios de pesquisa dedicados; volumes `:z` podem alterar
labels SELinux no Fedora, inclusive quando montados como read-only.

## Testes da Fase 2 (sem GPU, sem alterar imagens)

```sh
python3 -m unittest discover -s scripts -p 'test_phase2.py' -v
python3 scripts/phase2_cli.py math
python3 scripts/phase2_cli.py mock --output results/phase2/mock.json
python3 scripts/phase2_cli.py verify \
  --manifest experiments/fixtures/orca-manifest.json
python3 scripts/phase2_cli.py report \
  --manifest experiments/fixtures/orca-manifest.json \
  --output results/phase2/spatial-summary.json
```

A última operação audita os **200 pares**. Os relatórios por caso
ficam em `results/`, ignorados pelo Git. **Os únicos labels
verificados nos arquivos são 0 e 255**; o sentido clínico da
variante binária e licença de redistribuição ainda precisam
de documentação externa, acompanhada na Fase 5.


## Testar adaptadores e injeção (Fase 3)

```sh
python3 -m unittest discover -s scripts -p 'test_phase3.py' -v
python3 scripts/phase3_registry.py --output results/phase3/adapter-conformance.json
cd motor_inferencia
cargo test --locked experiment::tests
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
```

A Fase 3 usa apenas fixtures **numéricas** e contratos. A
paridade V0 com checkpoint oficial continua validada
separadamente, e o backend CUDA permanece indisponível
para modelos completos.

## Benchmark A/B reprodutível — Fase 4

```bash
python3 -m unittest discover -s scripts -p 'test_phase4.py' -v
python3 scripts/phase4_benchmark.py \
  --profile ci-cpu-mock \
  --output results/phase4/ci-benchmark.json
python3 scripts/phase4_validate.py \
  --input results/phase4/ci-benchmark.json --require-backend cpu

# Somente na workstation NVIDIA com CUDA e PyTorch CUDA:
bash scripts/v4-gpu-benchmark.sh results/phase4/gpu
```

O benchmark CPU utiliza delays **artificiais** e mede o
próprio harness, sem afirmar speedup algorítmico. O perfil
CUDA opcional mede somente cópias H2D/D2H e uma operação
aritmética pequena com eventos reais e sem fallback.
A execução local da RTX 5070 Ti ainda precisa ser feita;
consulte [os critérios de medição](docs/phase4-benchmarks.md).

## Verificar proveniência e integridade ORCA — Fase 5

```bash
python3 -m pip install jsonschema==4.23.0
python3 -m unittest discover -s scripts -p 'test_phase5.py' -v
python3 scripts/phase5_provenance.py \
  --summary results/phase5/summary.json \
  --lineage results/phase5/lineage.json
```

O auditor lê os 200 pares ORCA, valida o Git tree lock,
os hashes, os casos/lâminas e calcula somente métricas de
máscaras reais. O grafo com IDs de caso fica em `results/`,
fora do Git; a CI publica apenas o resumo agregado.
**O direito de redistribuir a cópia binária, o mapeamento
clínico e a escala física WSI permanecem não verificados.**

## GPU local: instrumentação, não algoritmo de pesquisa

```sh
bash scripts/v1-gpu-acceptance.sh results/v1-gpu
```

O script captura versões de driver, CUDA, Rust, CPU/GPU e Git SHA,
e executa os **smoke tests isolados** para residual, softmax e GEMM.
Falhas de GPU são propagadas, sem fallback para CPU. Também é possível
usar o serviço Docker `vit-gpu` do Compose.

Os probes existem **somente para validar a toolchain e servir como
fixtures**; não representam nova atenção, ganho de desempenho
ou qualquer melhoria de classificação.

## Referência matemática V0

O DINOv2 Base na grade nativa 518px produz:
`CLS=[1,768]`, `patch_tokens=[1,1369,768]`,
`spatial_map=[1,768,37,37]`. A CI de referência
[validou numericamente todos os tokens](https://github.com/jhserodio/exploring-vit-algorithms-improvments/actions/runs/45245472357)
com pesos reais e entrada sintética idêntica ao Hugging Face.
Isso não é um detector de OSCC.

Para repetir localmente, consultar [PHASE0.md](PHASE0.md).

## Onde seguir

[Roadmap somente de sandbox](roadmap.md) ·
[Análise de mudanças de escopo](docs/roadmap-reassessment.md) ·
[Ambiente Fase 1](docs/phase1-design.md) ·
[Harness de testes Fase 2](docs/phase2-test-harness.md) ·
[Adaptadores Fase 3](docs/phase3-adapters.md) ·
[Benchmark Fase 4](docs/phase4-benchmarks.md) ·
[Proveniência Fase 5](docs/phase5-provenance.md) ·
[Checklist operacional](test-checklist-roadmap.md).

O harness lê os pares já existentes em `ORCA_512x512/`; para
montá-los nos containers, configurar `DATA_DIR=./ORCA_512x512`.
Cropping e resize mantêm o hash e a geometria do par;
máscaras devem usar nearest-neighbor, sem classes inventadas.
**Aproximadamente 8,78% dos pixels 255 ficam fora do crop
central atual do V0.** Os 400 PNGs já estão rastreados
neste repositório público: revisar licença e atribuição
antes de republicação. Resultados, pesos e derivados
devem continuar fora do Git.


## Fase 6–7 — Registro e prontidão experimental

- **Fase 6:** manifesto imutável por SHA-256, comparação entre execuções,
  gates de corretude e provenance, estados de falha/OOM/exclusão
  e relatórios técnicos JSON/CSV/Markdown.
  [Contrato](docs/phase6-reproducibility.md).
- **Fase 7:** comandos operacionais Make, pipeline end-to-end de
  `baseline → mock_identity (passa) / mock_corrupt_first (rejeitado)
  → benchmark CPU → registro imutável`, CI CPU e CUDA-source
  separadas e runbook Fedora/RTX 5070 Ti.
  [Runbook e checklist](docs/phase7-readiness.md).

```bash
make preflight     # configuração; não executa CUDA
make test          # Python e Rust CPU, fmt e Clippy
make bench         # benchmark CPU controlado + pipeline de mocks
make smoke-gpu     # SOMENTE na workstation NVIDIA; exige GPU real
```

Os benchmarks de CPU são fixtures de instrumentação, não aceleração
científica. Não há inferência clínica nem inferência DINOv2 em CUDA.
`experiment-ready` significa que o harness para experimentos futuros
está pronto; `gpu-verified` exige execução na RTX física e logs reais.


## Revisão planejada: fases 3-R a 7-R

A [auditoria de integração e refatoração](docs/roadmap-refactor-3-7.md)
e o [roadmap](roadmap.md) registram uma segunda trilha **aberta**:
conectar o despacho dos operadores ao forward real do DINOv2, medir
operações efetivamente executadas, associar proveniência ORCA aos resultados
e exigir dois runs independentes para comparação.

**Importante:** a conclusão histórica das fases 3–7 descreve a
**sandbox de contratos e mocks**, não comprova que o modelo real já
aceite operadores intercambiáveis. O estado
`algorithm-experiment-ready` permanece pendente.
A branch `feat/updating-roadmap` é somente documental, com testes de
consistência do plano; a implementação virá depois.

Para verificar o plano junto com os contratos originais:
```bash
python3 -m unittest discover -s scripts -p 'test_roadmap_review.py' -v
make preflight
make test
make bench
```

Nenhuma modificação foi feita nas fases 1 e 2, no
`ORCA_512x512/`, nos modelos ou nos kernels.
