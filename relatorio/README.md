# Relatório técnico — construção da ViT Research Sandbox

**Projeto:** ambiente de pesquisa em Vision Transformers para estudos futuros de otimização de operadores, utilizando Rust, CUDA e o acervo ORCA de histopatologia de OSCC.  
**Base documental:** `main` em 6 de dezembro de 2026, commit `2aeb7bd`.  
**Escopo comprovado:** referência matemática V0 e infraestrutura das fases 1 a 7; **não** um algoritmo otimizado, modelo clínico ou forward CUDA integral.

## Como ler

Este diretório documenta o **passo a passo executado**. Cada arquivo apresenta objetivo, decisões técnicas, implementação, verificações, evidências e limites. A sequência é cumulativa, não uma proposta de trabalho já concluído:

| Ordem | Relatório | Entrega |
| --- | --- | --- |
| 00 | [V0 — Referência DINOv2](fases/00-v0-referencia.md) | Baseline FP32 real e comparação Hugging Face |
| 01 | [Fase 1 — Infraestrutura](fases/01-ambiente.md) | Rust, CUDA, containers, preflight e contratos |
| 02 | [Fase 2 — Harness ORCA](fases/02-harness-orca.md) | Integridade dos 200 pares, oráculos, geometria, testes |
| 03 | [Fase 3 — Adaptadores](fases/03-adaptadores.md) | Registry, capacidades, mock injection |
| 04 | [Fase 4 — Benchmarks](fases/04-benchmarks.md) | A/B estatístico CPU e instrumentação CUDA |
| 05 | [Fase 5 — Proveniência](fases/05-proveniencia.md) | Linhagem, regras de split, métricas técnicas |
| 06 | [Fase 6 — Reprodutibilidade](fases/06-registro.md) | Identidade de runs, SHA-256, resultados |
| 07 | [Fase 7 — Aceitação](fases/07-integracao.md) | Pipeline mock, comandos Make, CI e runbook |

A [linha de evolução e decisões](historico-e-decisoes.md) explica a separação entre infraestrutura e experimentos científicos. O [roadmap completo — arquivo histórico](../roadmap.md) e a [refatoração planejada](../docs/roadmap-refactor-3-7.md) registram o que **ainda falta implementar**. A documentação-base histórica está preservada nesta branch: [roadmap original](../roadmap.md), [checklist de testes e entregas](../test-checklist-roadmap.md), [PHASE0](../PHASE0.md), [PHASE1](../PHASE1.md) e [documentos de apoio](../docs/). Esses materiais são mantidos como evidência do desenvolvimento, não como dependências de runtime.

## Resultados principais comprovados

- Referência DINOv2 Base, 12 camadas / 12 cabeças / dimensão 768, produzindo CLS `[1,768]`, patches `[1,1369,768]` e mapa `[1,768,37,37]`. Padrão de paridade HF: erro absoluto e L2 relativo no máximo `0.001` em cada saída.
- Fonte ORCA existente: 200 pares de 512×512 (100 treino, 100 teste), 400 PNGs auditados; máscaras com valores 0 e 255; 101 grupos de casos inferidos de nomes, sem cruzamento detectado pela regra implementada.
- CPU Rust testado, CUDA 13.3 compilado em CI, adaptadores e fixtures testados, benchmark e registro mock demonstrados.
- Sem comprovação de semântica clínica da máscara binária, direitos de republicação, WSI físico, execução CUDA real no PC, aceleração científica ou qualidade de detecção de câncer.

## Como reproduzir as verificações atuais

```bash
python3 -m pip install jsonschema==4.23.0
make preflight
make test
make bench
# Na workstation com NVIDIA, driver e CUDA adequados:
make smoke-gpu
```

A branch `relatorio-ic` é o **arquivo técnico de documentação**. A branch `main` deve permanecer com código e configurações necessárias; a documentação detalhada pode ser consultada aqui sem fazer parte da distribuição operacional.

## Fontes de evidência

- [Validação independente do checkpoint](../docs/v0-validation.md)
- [Política e auditoria ORCA](../docs/orca-source-policy.md) · [Inventário](../docs/orca-dataset-audit.md)
- [Testes e histórico de implementação](../test-checklist-roadmap.md)
- [CI do repositório](https://github.com/jhserodio/exploring-vit-algorithms-improvments/actions)
