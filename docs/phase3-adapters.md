# Fase 3 — Capacidades, adaptadores e injeção experimental

**Estado:** concluída como infraestrutura de sandbox, não como
implementação de novo modelo, otimização ou backend GPU.

**Contratos ativos:** [Rust experiment.rs](../motor_inferencia/src/experiment.rs),
[trait ModelAdapter](../motor_inferencia/src/lib.rs),
[registry Python](../scripts/phase3_registry.py),
[configs dos adapters](../experiments/configs/phase3-adapters.json),
[perfis de preprocess](../experiments/configs/preprocess-profiles.json),
[testes Rust](../motor_inferencia/src/experiment.rs),
[testes Python](../scripts/test_phase3.py) e
[workflow](../.github/workflows/phase3-adapters.yml).

## 3.1 Capacidades explícitas

A trait `ModelAdapter` foi estendida com
`fn capabilities(&self) -> ModelCapabilities`. O contrato
declarado contém `model_id`, `checkpoint_id`,
revisão do pré-processamento, `patch_size`,
`grid_height/width`, `hidden_dim`, `has_cls`,
`register_tokens`, `token_order`, `dtype`, `layout`
e `supported_devices`. **CPU** é o único backend
realmente suportado por estes adapters. Declarar CUDA
neste registry sem suporte causa erro em vez de fallback.

| Adapter | Estado | Crop/patch | Grid | Hidden | Tokens | Registers |
| --- | --- | --- | --- | --- | --- | --- |
| `facebook/dinov2-base` | Referência original CPU | 518/14 | 37×37 | 768 | 1.370 | 0 |
| `mock-vit-p14-cls-v1` | Numérico, sem pesos | 28/14 | 2×2 | 3 | 5 | 0 |
| `mock-vit-p16-registers-v1` | Numérico, sem pesos | 32/16 | 2×2 | 3 | 7 | 2 |

Todos utilizam CLS. O mock com registers valida a extração
da sequência original `[CLS, REGISTERS, PATCHES]`, e os
testes contemplam também `[CLS, PATCHES, REGISTERS]`.
Os registers são removidos antes de formar
`DenseFeatures`; nunca se tornam pixels no CHW.

Os mocks produzem **tensores numéricos determinísticos**
usados para instrumentação, não imagens, rótulos
histopatológicos nem inferência neural aprendida.

## 3.2 Compatibilidade: matemática vs espaço

Dois adapters podem executar **o mesmo GEMM ou residual**
com entrada de shape comum `[4,3]`, mesmo tendo
patch 14 e 16. A capacidade
`same_kernel_fixture()` compara número de patches,
largura do embedding e dtype; depois a comparação
usa as mesmas entradas e tolerâncias.

Isso **não implica compatibilidade espacial**:
`spatially_compatible()` exige também patch size,
grid, perfil de preprocess, ordem de tokens e
quantidade de registers. O mock de patch 14 e
o de patch 16 devem **falhar** nessa validação.
Nenhuma generalização para um backbone real adicional
é alegada.

## 3.3 Operadores intercambiáveis

O `AblationRouter` aceita ID de ablação e seleção
explícita por `Kernel` (soma residual, GEMM,
softmax, LayerNorm e GELU):

- `CpuReference`: operação matemática de referência;
- `CandidateIdentity`: mock cujo resultado é idêntico;
- `CandidateCorruptFirst`: mock que perturba a primeira
  posição para comprovar o detector de erro;
- `Unsupported`/ausência de slot: erro explícito.

Cada registro reporta `ablation_id`, revisão da implementação,
backend efetivo, `max_abs`, `relative_l2` e `passed`.
Input inválido, shape incorreto, NaN/Inf, backend CUDA não
comprovado, slot ausente e configuração duplicada **falham**.

No Python, `phase3_registry.py` carrega os perfis JSON
versionados e reutiliza o oráculo matemático da Fase 2.
Não baixa pesos nem carrega outro modelo.

## 3.4 Preservação da referência V0

O perfil imutável `dinov2-v0-592-518-catmullrom-mask-nearest-v1`
mantém resize RGB 592, center crop 518,
patch 14, grade 37×37, média/DP de ImageNet
e revisão do checkpoint DINOv2
`f9e44c814b77203eaa57a6bdbbd535f21ede1415`.
O adaptador DINOv2 CPU existente continua chamando
seu `forward_dense` original: nenhuma inferência
real foi trocada por mock. A CI de checkpoint V0
continua separada.

Os perfis `mock-preprocess-p14-v1` e
`mock-preprocess-p16-v1` são **numéricos**, não
esquemas para gerar imagens. Mudanças no perfil V0
ou no ID de checkpoint são rejeitadas por testes.

## 3.5 Testes e fechamento

```bash
python3 -m unittest discover -s scripts -p 'test_phase3.py' -v
python3 scripts/phase3_registry.py --output results/phase3/conformance.json
cd motor_inferencia
cargo test --locked experiment::tests
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
```

**Critérios de aceite:** duas configurações mock passam
o mesmo contrato de GEMM/residual; mock de identidade
e baseline coincidem; corrupção deliberada é detectada;
incompatibilidades espaciais, register order inválida,
modelo ausente, slot de operação não registrado,
conversão implícita GPU→CPU e drift V0 são rejeitados.
GitHub Actions valida Rust e Python, publicando apenas
JSON agregado em `results/` (ignorado pelo Git).

**Fora do escopo:** execução CUDA real, novos backbones,
treino supervisionado, dados de pacientes adicionais,
alteração das imagens ou máscaras ORCA.

## Evolução planejada — Fase 3-R (ainda aberta)

A conclusão desta fase refere-se **somente à arquitetura mock/CPU de
contratos**. A execução real do DINOv2 hoje ocorre diretamente em
`dinov2.rs`, enquanto `AblationRouter` avalia fixtures em módulo
separado: **não existe substituição de atenção durante forward real**.

A nova Fase 3-R exige:

- Dividir `ModelAdapter`, `OperationBackend`, `ExperimentSpec` e
  `ExperimentRunner`, com rota explícita por operador e bloco.
- Preservar o caminho legado do checkpoint DINOv2, comparar
  referência/identity/corrupt-first **dentro do forward real**.
- Preservar contrato `[CLS,patches]`, grade 37×37, CHW, sem registers
  indevidos; revisar o registry Python que atualmente aceita apenas mocks.
- Acrescentar QKV/atenção escalada e trace de camada sem ampliar
  escopo para algoritmos novos, treinamento ou execução GPU fictícia.
- Reexecutar a paridade V0/HF e o harness F2 com dados imutáveis.

**Aceite:** R3-01..R3-09 no
[plano completo](roadmap-refactor-3-7.md). Nenhum desses itens
foi implementado por esta atualização de roadmap.
