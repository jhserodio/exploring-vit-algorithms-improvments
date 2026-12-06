# Fase 3 — Contratos de modelos, adaptadores e ablação com mocks

## Objetivo

Criar uma interface de experimentação que descrevesse a arquitetura de um Vision Transformer e detectasse incompatibilidades entre implementação de referência e candidato. Nesta fase, a injeção foi validada **em fixtures numéricas e modelos mock**, sem substituir nenhuma operação durante o forward do DINOv2 real.

## Passo a passo do desenvolvimento

1. **Inventário dos requisitos de modelo.** Foi definido o que os adaptadores precisam declarar: `model_id`, `checkpoint_id`, tamanho de entrada, dimensão de patch, grade espacial, `hidden_dim`, presença de CLS, quantidade de register tokens, ordem dos tokens, dtype, layout e dispositivos suportados.
2. **Contrato Rust de capacidade e feature.** `motor_inferencia/src/experiment.rs` contém `ModelAdapter`, `ModelCapabilities`, `DenseFeatures` e validadores. O executor CPU/FP32 permanece o caminho realmente implementado. Pedidos de CUDA incompatíveis não viram execução CPU silenciosa.
3. **Criar duas implementações mock.** `mock-vit-p14-cls-v1` (patch 14, CLS, sem registers) e `mock-vit-p16-registers-v1` (patch 16, CLS, 2 registers) emitem tensores determinísticos. Eles são diferentes de propósito para testar compatibilidade matemática sem mascarar incompatibilidade espacial.
4. **Definir slots de ablação.** `AblationRouter`, `OperationSlot` e as variantes `CpuReference`, `CandidateIdentity`, `CandidateCorruptFirst` e `Unsupported` permitem comparar referência e candidato em um operador numérico. O candidato identidade deve passar; um elemento perturbado deve ser detectado.
5. **Registrar contratos em JSON.** `experiments/configs/phase3-adapters.json` e `preprocess-profiles.json` documentam os perfis; `scripts/phase3_registry.py` valida o registro e executa a conformidade mock. O registro inicial inclui DINOv2 Base **como descritor**, não como um runner real no Python.
6. **Adicionar gates negativos.** Os testes cobrem shapes inválidos, ordem CLS/patch/register, mistura de patch 14 e 16, dtype/device/layout incompatíveis, entradas não finitas, slots ausentes e tentativa de fallback.

## Verificação

```bash
python3 -m unittest discover -s scripts -p 'test_phase3.py' -v
python3 scripts/phase3_registry.py --output results/phase3/adapter-conformance.json
cargo test --locked --manifest-path motor_inferencia/Cargo.toml experiment::tests
```

Os testes de Rust e Python, mais [CI Fase 3](../../.github/workflows/phase3-adapters.yml), validaram a configuração mock. A paridade Hugging Face V0, independente da Fase 3, continuou como gate de não regressão.

## Limites e débito reconhecido

O código de `motor_inferencia/src/dinov2.rs` ainda calcula a atenção, o MLP e os residuais diretamente, sem chamar o router; o `AblationRouter` apenas compara tensores de teste. Portanto **não existe demonstração de execução de um algoritmo alternativo em um Transformer real**. A Fase 3-R deverá introduzir `ExperimentSpec`, `OperationBackend` e despacho por camada, sem alterar os pesos ou a geometria V0.

**Fontes:** [especificação da fase](../../docs/phase3-adapters.md), [contratos Rust](../../motor_inferencia/src/experiment.rs), [registry](../../scripts/phase3_registry.py), [plano de refatoração](../../docs/roadmap-refactor-3-7.md).
