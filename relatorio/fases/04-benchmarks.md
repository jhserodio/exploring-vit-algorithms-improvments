# Fase 4 — Instrumentação de benchmarks A/B e perfis CPU/GPU

## Objetivo

Criar um protocolo reproduzível para comparar implementações matemáticas **quando existirem**, com atenção especial a warmup, pareamento de amostras, tempos de kernel, transferências e diferenças entre instrumentação e performance científica.

## Etapas implementadas

1. **Definir o protocolo A/B.** `scripts/phase4_benchmark.py` organiza execução de baseline e candidato com warmup, repetições e ordem AB/BA alternada para reduzir viés temporal. Foram introduzidas estatísticas como p50/p95, dispersão e intervalo de confiança bootstrap.
2. **Fixar workloads.** `experiments/configs/phase4-workloads.json` descreve perfis por device, dtype, batch, tokens, tiles, workers e seed. Alguns shapes são fixtures numéricas (tokens 5, 7 e 1.370; batches 1/2/4), **não** declaração de batch completo já aceito pelo forward DINOv2 Rust.
3. **Medir o harness CPU.** O relógio usado é real (`perf_counter_ns`), mas o trabalho medido nos perfis atuais é **checksum de dados numéricos e atraso simulado (sleep)**. Essa medição prova que o cronômetro, a sequência AB/BA e o agregador funcionam; não mede aceleração algorítmica.
4. **Desenvolver o smoke CUDA opcional.** `scripts/phase4_cuda.py` utiliza PyTorch, CUDA Events e sincronização para medir operações aritméticas pequenas e cópias H2D/D2H com GPU disponível; sem GPU real o script deve recusar execução. Ele não mede os kernels Rust CUDA do DINOv2.
5. **Implementar validação de resultados.** `phase4_validate.py` e o schema do relatório rejeitam dados incompletos, hardware declarado falsamente, warmup ausente, casos OOM inconsistentes, estatísticas forjadas e fallback implícito.
6. **Adicionar evidências automatizadas.** O profile `ci-cpu-mock` funciona em runners CPU; `scripts/v4-gpu-benchmark.sh` exige workstation CUDA real. A CI de source compila CUDA, mas não possui acesso comprovado à RTX 5070 Ti.

## Reprodução

```bash
python3 -m unittest discover -s scripts -p 'test_phase4.py' -v
python3 scripts/phase4_benchmark.py --profile ci-cpu-mock --output results/phase4/ci-benchmark.json
python3 scripts/phase4_validate.py --input results/phase4/ci-benchmark.json --require-backend cpu

# Somente no computador com GPU NVIDIA realmente disponível:
bash scripts/v4-gpu-benchmark.sh results/phase4/gpu
```

## Resultado e interpretação

A **infraestrutura de medição** e os testes adversariais foram concluídos. Nenhum valor de velocidade de fixtures deve ser usado para afirmar melhora do DINOv2 ou do diagnóstico de OSCC. Comparações CPU vs CUDA em caminhos diferentes não definem speedup de uma implementação matemática equivalente.

## O que falta

A Fase 4-R deverá integrar medição ao `OperationBackend` do forward real, com mesmos dados/pesos, paridade numérica antes de timing e tempos separados por operador, bloco, modelo, preprocessing, H2D/D2H e JIT. Medição da operação escolhida é pré-condição para alegar ganho científico.

**Fontes:** [documento técnico](../../docs/phase4-benchmarks.md), [benchmark](../../scripts/phase4_benchmark.py), [opcional CUDA](../../scripts/phase4_cuda.py), [testes](../../scripts/test_phase4.py).
