# Fase 5 — Proveniência, isolamento de casos e métricas técnicas ORCA

## Objetivo

Amarrar cada operação de teste aos **arquivos originais** e tornar explícitos os limites dos metadados disponíveis. O projeto manipula imagens histopatológicas; hashes e transformações são observáveis, enquanto classe tumoral clínica, posição física da lâmina e permissão de redistribuição não podem ser inventadas.

## Passo a passo

1. **Consolidar os dados disponíveis.** O inventário da Fase 2 já provava 200 pares imagem/máscara, 400 arquivos PNG e máscaras binárias 0/255. `scripts/phase5_provenance.py` usa os mesmos manifests e trava de árvore para impedir mudança silenciosa da fonte.
2. **Estabelecer identidade de caso inferida.** A nomenclatura TCGA permite agrupar case/slide/core e checar isolamento dos splits `training` e `testing`. São 101 grupos inferidos dos nomes; isso detecta sobreposição de IDs, mas não valida externamente identidade de paciente, scanner ou hospital.
3. **Formalizar grafo de linhagem.** Para cada origem são registrados hashes, IDs internos e transformações derivadas. A cobertura de máscara na grade de patches de 37×37 é uma *métrica espacial técnica*; não é predição de câncer e não altera o PNG original.
4. **Manter metadata físico como desconhecido.** Os esquemas de `experiments/schemas/` têm campos de WSI (`x/y/level/magnification/micrometers_per_pixel`) que permanecem `null` sem fonte verificável. Preencher valores imaginários falha nos testes de integridade.
5. **Separar 0/255 de classes clínicas.** O artigo/site ORCA original descreve três classes; a cópia utilizada tem duas intensidades. `experiments/configs/orca-provenance-policy.json` registra que a correspondência clínica da variante binária não está confirmada; nenhum Dice/IoU tumoral ou sensibilidade clínica foi validado.
6. **Controlar publicação.** Os 400 PNGs já estão versionados, mas isso não comprova permissão para outras cópias. Os detalhes por arquivo/ID ficam locais em `results/`; na CI podem ser publicados apenas relatórios agregados. A política continua `do_not_redistribute_new_copies`.
7. **Validar dados adversariais.** `scripts/phase5_metrics.py` diferencia origem de métricas de cobertura espacial; as verificações rejeitam métricas de operação sem proveniência, derivações ilegais, hash/transformação divergente e alegações clínicas não fundamentadas.

## Reprodução

```bash
python3 -m pip install jsonschema==4.23.0
python3 -m unittest discover -s scripts -p 'test_phase5.py' -v
python3 scripts/phase5_provenance.py \
  --summary results/phase5/summary.json \
  --lineage results/phase5/lineage.json
```

## Entrega e limites

A Fase 5 encerrou a **cadeia técnica** de integridade e metadados para as fontes já existentes. A associação da medição de um operador real ao hash de input e ao modelo executado depende da Fase 5-R e da implementação da Fase 3-R. Faltam licença/cadeia de binarização, escala WSI e semântica clínica confirmadas.

**Fontes:** [especificação](../../docs/phase5-provenance.md), [política](../../docs/orca-source-policy.md), [inventário](../../docs/orca-dataset-audit.md), [código](../../scripts/phase5_provenance.py).
