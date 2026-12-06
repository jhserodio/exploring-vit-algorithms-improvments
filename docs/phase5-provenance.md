# Fase 5 — Proveniência, integridade e esquemas do ORCA

**Status de implementação:** instrumentos versionados e execução em CI.
**Limites externos ainda não resolvidos:** origem da binarização,
reinterpretação clínica dos rótulos, identidade clínica além dos nomes,
coordenadas físicas da WSI e autorização de redistribuição.

Esta etapa verifica o acervo **já existente**, não cria imagens,
máscaras, novos labels, treinamento, inferência ou indicadores clínicos.

## Fonte e evidências

1. [Site oficial ORCA](https://sites.google.com/unibas.it/orca/home):
   dados originados do TCGA, 100 amostras de *validation* e 100 de
   *test*, uso educacional, nenhuma garantia de usabilidade e pedido
   explícito de citação.
2. [Martino et al., Applied Sciences 2020, 10(22), 8285](https://www.mdpi.com/2076-3417/10/22/8285):
   versão histórica com três classes da máscara: tumor em branco,
   tecido não tumoral em cinza e não tecido em preto. O artigo descreve
   recortes de WSI e resize para 512×512.
3. [Manifest local](../experiments/fixtures/orca-manifest.json)
   com 200 pares RGB/máscara e SHA-256:
   **os arquivos efetivamente presentes têm máscara binária 0/255**,
   não três classes. Isso NÃO prova como foram binarizados.

O fato de o site dizer *validation/test* e a nossa árvore dizer
`training/testing` **não permite afirmar que os splits são os mesmos**.
O software preserva os nomes existentes sem renomear/reparticionar.

## 5.1 Isolamento por case, slide e core

O arquivo `TCGA-XX-XXXX-..._<core>.png` define somente grupos inferidos:

- `case_id`: prefixo TCGA do filename;
- `slide_id`: nome do arquivo sem `_<core>`;
- `core_id`: sufixo `_0` ou `_1`;
- `split`: subdiretório original, nunca escolhido por sorteio.

São 200 pares: **51 grupos de caso/lâmina em training** e
**50 em testing**, sem interseção pelo nome. Em training,
49 têm dois recortes e dois têm apenas um; em testing, os
50 grupos têm dois recortes.

`phase5_provenance.py` compara hashes de todos os RGB e
máscaras e rejeita duplicação byte a byte, repetição de pares,
trocas de split e origens declaradas incompatíveis.

**Limite:** SHA-256 e filename detectam cópia exata e
derivação *declarada* no grafo, mas não provam a ausência
de duplicatas perceptuais não documentadas, nem equivalência
de paciente em metadados clínicos externos.

## 5.2 Linhagem rastreável de transformações

O registry local de registros
[`orca-lineage.schema.json`](../experiments/schemas/orca-lineage.schema.json)
contém nós originais com os SHA-256 do par, caso, slide, core,
split, dimensões e semântica técnica binária.

Derivações exigem `parent_id` apontando para a origem
imobilizada, mesma identidade/caso/split/hashes e transformação
verificável. Implementadas:

- `mask_patch_coverage`: lê **a máscara real**,
  aplica 512→592 com nearest-neighbor, center crop 518,
  calcula estatísticas e um digest da grade 37×37.
  Gera **somente metadados numéricos**; não escreve
  imagem nem overlay.
- `crop_plan`: descreve um possível crop dentro dos
  512×512 originais com coordenadas e tamanho de saída;
  não executa crop e não alega um arquivo criado.

Qualquer descendente que tenta alterar `case_id`,
`slide_id`, `split`, `source_pair_id`, máscara,
RGB original, geometria ou digest é rejeitado. No futuro,
uma versão do contrato poderá registrar artefatos criados
realmente a partir do acervo — nunca fontes independentes.

## 5.3 Propriedades físicas: declarar desconhecido

Os PNGs fornecidos são recortes 512×512, sem coordenadas
verificadas de WSI. O schema de origem inclui os campos
`x`, `y`, `level`, `magnification`,
`micrometers_per_pixel` e `evidence_id`; para **esta
revisão, todos são explicitamente `null`**.

O artigo citar aquisições de 20×/40× não é suficiente
para inferir magnificação ou escala de um **recorte
específico**, muito menos o offset original da WSI.
Valores físicos não fornecidos falham no validador.

## 5.4 Semântica binária e direitos

[Política versionada](../experiments/configs/orca-provenance-policy.json)
adota valores técnicos:
`0 = binary_background`, `255 = binary_foreground`,
sem converter esses termos em diagnóstico.

**Proveniência clínica original:** não verificada.
**Autorização de redistribuição da cópia binária:** não confirmada.
**Decisão operacional:** não distribuir novas cópias, não
alterar ou remover automaticamente os PNGs já publicados
sem decisão do responsável.

O próprio site oficial descreve uso educacional, mas
isso não constitui, por si só, licença expressa
de redistribuição de dados e derivados. A origem TCGA
e os direitos sobre anotações podem envolver condições
distintas. Para mudar o status, será necessária
comprovação documental dos responsáveis pelo dataset;
o script rejeita a promoção artificial para
`permission_confirmed`.

## 5.5 Métricas técnicas para experimentos futuros

Existem dois esquemas adicionais:

- [`phase5-technical-metric.schema.json`](../experiments/schemas/phase5-technical-metric.schema.json):
  ID da fonte, digest, split, revisão de transformação,
  device, valor/unidade e campos de WSI desconhecidos;
- [`phase5-summary.schema.json`](../experiments/schemas/phase5-summary.schema.json):
  resumo agregado seguro para CI, sem arquivos, pixels
  ou IDs TCGA individuais.

Implementação: [`phase5_metrics.py`](../scripts/phase5_metrics.py).
Na revisão atual, aceita medições de **cobertura binária** das
máscaras reais. O schema reserva nomes de erros numéricos
e latência para fases futuras, mas o runtime não aceita
esses nomes sem uma fonte de medição correspondente.
`Dice`, `sensitivity`, `specificity`, inferência de
tumor e rótulos clínicos não são registrados aqui.

## 5.6 Testes e execução

```bash
python3 -m pip install jsonschema==4.23.0
python3 -m unittest discover -s scripts -p 'test_phase5.py' -v

python3 scripts/phase5_provenance.py \
  --dataset ORCA_512x512 \
  --manifest experiments/fixtures/orca-manifest.json \
  --policy experiments/configs/orca-provenance-policy.json \
  --lock experiments/configs/orca-source-lock.json \
  --summary results/phase5/summary.json \
  --lineage results/phase5/lineage.json
```

O último comando verifica SHA-256 contra os originais,
Git tree lock, isolamento dos 101 grupos e as
transformações métricas dos 200 pares.

`results/phase5/lineage.json` fica **somente no workspace
local/runner** e contém IDs de arquivos, sem pixels.
A [CI de proveniência](../.github/workflows/phase5-provenance.yml)
publica exclusivamente `summary.json`, agregado e
sem identidades individuais.

### Testes negativos obrigatórios

- Troca de caso/slide/split, bytes duplicados, derivação
  sem pai, transformação fora do limite, digest ou
  cobertura alterada: **falha**.
- Injeção de µm/px, nível WSI ou magnificação sem prova:
  **falha**.
- Declarar licença concedida sem comprovação ou
  `255` como rótulo clínico verificado: **falha**.
- Registrar score diagnóstico, device fictício,
  fonte errada ou métrica numérica sem referência:
  **falha**.
- Os 200 pares originais, as 200 derivações numéricas
  rastreadas e o relatório agregado válido: **passam**.

**Gate:** integridade e proveniência técnica verificadas;
lacunas legais, históricas e clínicas *registradas como
desconhecidas*, nunca preenchidas sem documentação.

## Evolução planejada — Fase 5-R (ainda aberta)

Preservar os 200 pares originais, a linhagem e os validadores existentes.
Conectar a cadeia `ORCA SHA → preprocess V0 → operação/execução →
digest de features/medição` somente via metadados.
`operation_measurement` deverá ter proveniência própria; não utilizar
`mask_patch_coverage` como fonte de tempo/erro de algoritmo.

Os campos de posição física WSI continuam `null` sem evidência,
o significado clínico de 0/255 continua não confirmado, e a validação
de divisão por caso inferido não substitui metadados de pacientes.

**Aceite:** R5-01..R5-02 no
[plano completo](roadmap-refactor-3-7.md). Não há novas imagens,
máscaras, rótulos ou alegações clínicas nesta revisão.
