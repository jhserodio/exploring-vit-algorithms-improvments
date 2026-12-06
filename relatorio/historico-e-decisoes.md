# Histórico das decisões e distinção dos resultados

## Escopo e cronologia

A sequência V0→F7 foi uma fase de **preparação de ambiente, validação numérica, geometria, infraestrutura de benchmark e registro**, concluída durante novembro e dezembro de 2026. Os documentos históricos originais permanecem na branch de relatório para preservar decisões do desenvolvimento, inclusive a troca de escopo que impediu iniciar prematuramente um algoritmo de atenção otimizado.

A organização original de `feat/testing-background` foi consolidada na `main`. Em 6 de dezembro de 2026 foi criado o plano 3-R..7-R para fechar uma lacuna técnica importante: o `AblationRouter` de fixtures não participa do forward do DINOv2 real. Portanto, as fases 3–7 históricas estão concluídas **como infraestrutura de mocks**, não como plataforma de experimentação algorítmica real.

## Definições que não devem ser confundidas

| Estado | Evidência necessária | Situação |
| --- | --- | --- |
| Baseline V0 numérico | Pesos originais e comparação CLS/patches/CHW com HF | Validado |
| `source-ready` | Build Rust CUDA, contratos, toolchain pinada | Validado em CI |
| `sandbox-ready` | ORCA/harness, mocks, benchmark e registro técnicos | Validado como infraestrutura |
| `gpu-verified` | Logs de execução física com CUDA/runtime e GPU local | Pendente |
| `algorithm-experiment-ready` | Candidato executado dentro de camada real do DINOv2, comparado e medido | Pendente |
| Avaliação clínica | Protocolo de tarefa, mapeamento de classes e labels validados | Não realizada |

## Decisões de risco

1. Nenhuma imagem sintética deve substituir ou ampliar os 200 pares reais. Derivados geométricos são computados das fontes em memória.
2. O fato de a máscara local ser 0/255 não comprova seu significado clínico. A documentação ORCA original descreve três classes; a variante binária precisa de atribuição rastreável.
3. Não presumir permissões de redistribuição adicionais sobre os 400 PNGs já versionados.
4. Não usar `testing` como dataset de ajuste de novas hipóteses e não confundir isolamento TCGA inferido por nome com validação de identidade hospitalar.
5. Não apresentar tempos mock checksum/sleep ou PyTorch add/copy como aceleração da atenção no modelo real.
6. Não tratar duas serializações do mesmo benchmark como duas execuções independentes. Essa correção é requisito de F6-R, não entrega da infraestrutura histórica.
7. O custo CUDA-source de CI não prova runtime GPU; hardware-alvo é RTX 5070 Ti.

## Próximos passos técnicos, não realizados

Conforme [roadmap detalhado](../docs/roadmap-refactor-3-7.md): definir `ExperimentSpec`/`OperationBackend`, despachar operações por camada real do DINOv2, introduzir trace opcional, garantir paridade com V0, medir backend verdadeiro, registrar proveniência de cada execução e finalizar E2E com checkpoint. Nenhuma dessas tarefas foi dada como encerrada apenas pela redação do relatório.

**Fonte de decisões:** [reavaliação de escopo](../docs/roadmap-reassessment.md) e [roadmap histórico](../roadmap.md).
