# Fase 2 — Harness de regressão numérica e espacial ORCA

**Estado:** IMPLEMENTAÇÃO CONCLUÍDA; contratos e execução end-to-end
validados com os dados existentes. **Nenhum algoritmo novo ou modelo
clínico foi construído nesta fase.**

## Evidências de dados e código

- [Inventário ORCA e cobertura geométrica](orca-dataset-audit.md).
- [Condições de fonte, interpretação binária e permissões](orca-source-policy.md).
- [Manifest congelado SHA-256 de 200 pares](../experiments/fixtures/orca-manifest.json).
- [Contrato JSON Schema](../experiments/schemas/orca-manifest.schema.json).
- [Lock do acervo por Git tree SHA](../experiments/configs/orca-source-lock.json).
- [Fixtures matemáticas](../experiments/fixtures/numeric_cases.json).
- [CI Fase 2](../.github/workflows/phase2-harness.yml);
  [auditor independente](../.github/workflows/orca-dataset-audit.yml).
- [Código de leitura/validação](../scripts/phase2_orca.py),
  [oráculo/comparador](../scripts/phase2_numeric.py),
  [CLI/reporter](../scripts/phase2_cli.py),
  [testes negativos](../scripts/test_phase2.py),
  [geometria Rust](../motor_inferencia/src/orca.rs).

## 2.0 — Corpus já disponível

200 imagens RGB 512×512 e 200 máscaras grayscale 512×512
com pareamento 1:1: 100 em training e 100 em testing.
IDs TCGA deduzidos de filenames (51/50 casos), sem overlap.
Os 200 arquivos de máscara contêm **somente 0 e 255**;
não há uma terceira classe. Nunca inventar máscara, imagem,
labels tumorais, resolução WSI, magnificação nem µm/px.

Os arquivos originais já estão rastreados no Git público;
testes não geram novos arquivos de imagem nem republicam
máscaras ou overlays. A licença para redistribuição e
semântica clínica da binarização **continuam não
confirmadas**, conforme política de fontes e Fase 5.

## 2.1 — Manifest e imutabilidade

`experiments/fixtures/orca-manifest.json` tem 200 entradas
com `case_id`, `core_id`, `split`, caminhos,
SHA-256 da imagem/máscara, `source_width/height=512`,
`mask_values=[0,255]`, seed, modelo,
`dtype/layout`, tolerâncias e revisão de preprocess.
Campos WSI/µm/px são `null`; não se inferem metadados
físicos por analogia.

O parser valida dados reais **sem editá-los** e rejeita
par errado, path escape, hash divergente, label inválido,
imagem com forma incorreta, repetição e vazamento de caso.
O Git tree SHA fonte está fixado no lock.

## 2.2 — Oráculo e comparador numérico

As operações matemáticas independentes em Python stdlib
(GEMM, residual, softmax com máscara, LayerNorm, GELU exata,
QKV, projeção de patch e atenção) usam fixtures numéricas
finitas e determinísticas. `ReferenceOracle` produz
uma saída de operação CPU e `CandidateExecutor` recebe
um `TensorFrame` imutável. Candidatos de identidade, erro
numérico e permutação demonstram o fluxo de comparação.

O comparador valida antes de calcular erros:
shape, dtype, layout, dispositivo solicitado/efetivo,
seed, fonte, modelo e ordem de tokens. Para tensores
válidos, exige simultaneamente:

`max_abs = max_i |candidate_i - reference_i|`

`relative_L2 = ||candidate-reference||₂ / max(||reference||₂, 1e-12)`

NaN/Inf, shape, backends divergentes, alteração de
patches ou tolerância excedida produzem falha explícita.
Não existe fallback silencioso de GPU para CPU.
O oráculo Rust com checkpoint DINOv2 real **continua no
workflow V0 separado**, não é representado pelo mock.

## 2.3 — Máscara e geometria de 37×37

`motor_inferencia/src/orca.rs` usa o pré-processamento
**RGB real do V0**: entrada 512×512, resize para 592×592
com CatmullRom, crop central 518×518. A máscara
recebe exatamente a mesma transformação geométrica,
mas com interpolação **nearest-neighbor**, preservando
somente 0/255.

A cobertura da classe de intensidade 255 é computada
na grade row-major **37×37, patch 14×14**; o token CLS
não está nesse mapa. Contratos de affine guardam
origem, crop e volta para coordenadas da imagem 512.
O harness registra frações preservadas e perdidas
na máscara **sem alegar segmentação prevista**.

O auditor anterior calculou aproximadamente 8,78%
dos pixels 255 fora do crop equivalente original;
é uma estimativa geométrica, não a saída de inferência.
O harness novo também mede cobertura após
nearest-neighbor, distinta da estimativa original.

## 2.4 — Testes negativos e evidência

- **Passa:** 200 pares corretos e mock-identidade.
- **Falha esperada:** SHA adulterado, máscara do outro
  core, nome/ID incompatível, duplicata, split vazado,
  crop deslocado, permutação de patches e valor 127
  inserido numa máscara 0/255 **apenas em memória**.
- **Falha esperada:** shape/dtype inválido, NaN,
  fallback GPU→CPU, valor de candidato fora da
  tolerância, máscara de softmax inválida.
- **Verifica:** normalização com logits extremos,
  softmax de 1.370 tokens com padding, determinismo
  de seed, saída numérica por operação e grid conservativo.

Um teste negativo é bem-sucedido **somente quando
a corrupção é rejeitada**.

## 2.5 — Execução local e CI

A partir da raiz do repositório:

```sh
python3 -m unittest discover -s scripts -p 'test_phase2.py' -v
python3 scripts/phase2_cli.py math
python3 scripts/phase2_cli.py mock --output results/phase2/mock.json
python3 scripts/phase2_cli.py verify \
  --manifest experiments/fixtures/orca-manifest.json
python3 scripts/phase2_cli.py report \
  --manifest experiments/fixtures/orca-manifest.json \
  --output results/phase2/spatial-summary.json
cd motor_inferencia && cargo test --locked
```

`report` percorre **todos os 200 pares** por padrão.
Os relatórios individuais com case IDs, hash, affine,
cobertura e métricas ficam em `results/phase2/cases/`,
ignorados pelo Git. A CI publica apenas
`spatial-summary.json`; a auditoria anterior também
publica só métricas agregadas.

A pipeline recomputa o manifest SHA-256 com fonte
imutável e faz comparação byte a byte com o
snapshot commitado antes de liberar os testes.
Paridade numérica de pesos DINOv2 no V0 é
reproduzível separadamente, sem necessidade
de baixar checkpoints nos testes da Fase 2.

**Limites:** nenhuma otimização GPU, inferência clínica,
alteração do dataset, nova máscara ou redistribuição
é introduzida nesta fase.
