# Fase 2 — Harness numérico e espacial sobre o acervo ORCA

## Objetivo e condição de entrada

Usar **exclusivamente as imagens e máscaras originais disponíveis** para testar integridade, transformações espaciais e os contratos de comparação. São permitidas matrizes artificiais somente como fixtures **numéricas**, nunca imagens ou máscaras sintéticas independentes.

## Passo a passo

1. **Inventariar a fonte antes de processar.** `scripts/audit_orca_dataset.py` verificou 200 imagens RGB8 e 200 máscaras grayscale8, 512×512, distribuídas entre 100 pares `training` e 100 `testing`. Foram inspecionados arquivos PNG, nomes, pareamentos, CRC, duplicatas e grupos TCGA inferidos dos filenames.
2. **Congelar a origem.** `experiments/fixtures/orca-manifest.json` registra hashes SHA-256 por par; `experiments/configs/orca-source-lock.json` guarda a árvore Git de referência. O pipeline rejeita alteração inesperada de bytes, classe ou split.
3. **Criar leitor e comparador.** `scripts/phase2_orca.py` valida fonte e geometria; `phase2_numeric.py` define tensores e oráculos CPU determinísticos. Os candidatos de teste incluem identidade, perturbação numérica e troca de tokens para provar que a validação realmente detecta erro.
4. **Reproduzir a geometria V0.** A imagem 512×512 é redimensionada para 592×592 usando CatmullRom e recortada centralmente para 518×518. A máscara é amostrada com nearest-neighbor para preservar 0/255; as anotações são relacionadas à grade de patches 37×37 com patches 14×14.
5. **Construir os testes adversariais.** Foram criados casos para hashes inválidos, máscara órfã, classes inesperadas, split alterado, coordenadas de crop trocadas, patch-order incorreta, NaN/Inf, tolerância excedida e fallback não autorizado.
6. **Registrar sem republicar imagens.** `phase2_cli.py` gera JSON técnico local em `results/`; a CI publica apenas metadados agregados. A identidade e o comportamento negativo fazem parte do gate de aceitação.

## Números observados e limites

Foram identificados **101 grupos TCGA inferidos por nome**, sem interseção de grupo detectada pela regra de split implementada. As máscaras contêm **apenas 0 e 255**; não há confirmação independente de que representam as classes clínicas originais do ORCA. O crop elimina aproximadamente **8,78% dos pixels com intensidade 255**, estimativa geométrica de origem; **59/200** máscaras têm mais de 10% desses pixels fora do crop. Não é métrica de tumor ou de qualidade de modelo.

## Reproduzir os gates

```bash
python3 -m unittest discover -s scripts -p 'test_phase2.py' -v
python3 scripts/phase2_cli.py math
python3 scripts/phase2_cli.py mock --output results/phase2/mock.json
python3 scripts/phase2_cli.py verify --manifest experiments/fixtures/orca-manifest.json
python3 scripts/phase2_cli.py report --manifest experiments/fixtures/orca-manifest.json --output results/phase2/spatial-summary.json
```

**Referências:** [Harness](../../docs/phase2-test-harness.md) · [Inventário de fonte](../../docs/orca-dataset-audit.md) · [Política de origem](../../docs/orca-source-policy.md).
