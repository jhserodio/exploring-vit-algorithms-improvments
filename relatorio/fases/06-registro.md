# Fase 6 — Registros reprodutíveis e comparação de experimentos

## Objetivo

Registrar ambiente, entrada, execução e resultados de benchmark para auditoria posterior. A implementação desta etapa utiliza o **harness CPU/mock**, não o forward real com um algoritmo candidato.

## Passo a passo executado

1. **Definir metadados obrigatórios.** `scripts/phase6_registry.py` registra identidade do Git, dados ORCA, configurações, preprocess, seed, adapter, tipo de execução, estado de sucesso/erro e benchmark produzido pela fase 4.
2. **Distinguir versões e bytes.** Foi estabelecida a distinção entre ID/revisão de checkpoint e **SHA-256 real dos pesos**; sem carregamento efetivo, o hash não pode ser afirmado como verificado. A mesma regra vale para GPU/device: código compilado não é execução real.
3. **Criar o manifesto endereçado por conteúdo.** Os registros são serializados em JSON estável, identificados por seu próprio SHA-256 e acompanhados de relatórios técnicos CSV e Markdown. Alterações de identidade, resultados ou configuração devem afetar o fingerprint.
4. **Implementar comparação de registros.** O comparador impõe consistência de fonte, modelo/adapter, kernel/configuração e parâmetros relevantes. Tempo e diferenças de velocidade são **informativos**, não gates rígidos de CI.
5. **Tratar falhas de forma explícita.** Foram previstos estados de falha, exclusão e OOM, sem fabricá-los como casos de sucesso. A política impede divulgar dados de imagem/IDs sensíveis nos sumários agregados.
6. **Criar testes de regressão.** `scripts/test_phase6.py` verifica determinismo de serialização, comparação, divergências de identidade, exclusões e erros de entrada.

## Executar

```bash
python3 -m unittest discover -s scripts -p 'test_phase6.py' -v
python3 scripts/phase4_benchmark.py \
  --profile ci-cpu-mock \
  --output results/phase4/a.json
python3 scripts/phase6_registry.py collect \
  --kind CPU-CI --benchmark results/phase4/a.json \
  --output results/phase6/a
```

O registro JSON não cria máscaras nem copia pixels ORCA. Ver [comandos de comparação e exclusão](../../docs/phase6-reproducibility.md) para o contrato completo.

## O que foi comprovado

O registro é **reproduzível como artefato técnico** para as mesmas entradas, e as verificações de identidade detectam divergências. Essa propriedade não significa que dois registros JSON tenham sido gerados por duas execuções científicas independentes.

## Limite identificado na auditoria

O pipeline histórico da fase 7 reaproveita o mesmo objeto de benchmark em duas serializações. Isso testa a integridade do registry, **não** a repetibilidade temporal de dois runs. A Fase 6-R deverá separar `experiment_id` e `run_id`, registrar o operador/camada/código realmente executado e realizar runs independentes antes de uma alegação científica.

**Fontes:** [especificação](../../docs/phase6-reproducibility.md), [implementação](../../scripts/phase6_registry.py), [testes](../../scripts/test_phase6.py) e [plano 6-R](../../docs/roadmap-refactor-3-7.md).
