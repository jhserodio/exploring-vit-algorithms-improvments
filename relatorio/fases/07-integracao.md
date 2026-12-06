# Fase 7 — Integração da sandbox, CI e aceite operacional

## Objetivo

Fechar a etapa de infraestrutura com comandos únicos para verificar configuração, contratos, dataset, operações mock, estatística de benchmark e registro reprodutível, mantendo CUDA físico como verificação separada.

## Passo a passo executado

1. **Definir pontos de entrada.** O `Makefile` expõe `preflight`, `test`, `bench` e `smoke-gpu`. Os três primeiros operam sem placa NVIDIA; o último exige hardware, driver e toolkit reais.
2. **Integrar o caminho numérico.** `scripts/phase7_pipeline.py` monta uma sequência de baseline, `mock_identity` e `mock_corrupt_first` sobre uma GEMM numérica 4×3. O comparador aceita a identidade e rejeita a corrupção para demonstrar que a detecção de erro está ligada ao executor, não a um status escrito manualmente.
3. **Agregar tempo e metadados.** A fase 4 fornece cronometração CPU sobre checksum/sleep; a fase 6 serializa o relatório. Isso exercita os contratos entre módulos, não mede um kernel real do Transformer.
4. **Adicionar gates de regressão.** `scripts/test_phase7.py` cobre sequência positiva e negativa, valores de status e integridade técnica. A CI também revisa que `gpu_runtime_verified`, `clinical_validated` e `new_images_or_masks_created` não sejam falsamente marcados como verdadeiros.
5. **Organizar os workflows.** Os workflows CPU executam preflight, Python, testes Rust, rustfmt e Clippy; a compilação CUDA-source é independente do runtime GPU. Auditorias ORCA e validações específicas F2–F6 continuam isoladas para diagnóstico de falhas.
6. **Documentar a execução local RTX.** `scripts/v7-gpu-readiness.sh` coordena `v1-gpu-acceptance.sh` e `v4-gpu-benchmark.sh`, registra ambiente e falha se faltar driver, `nvcc` ou PyTorch CUDA. O hardware-alvo é a RTX 5070 Ti, mas a execução local não foi considerada confirmada por compilar a CI.
7. **Definir limites de aceite.** `sandbox-ready` significa que o harness de mocks e contratos está pronto; `algorithm-experiment-ready` só ocorrerá após injetar e medir uma operação alternativa dentro do forward DINOv2 real.

## Reprodução

```bash
python3 -m pip install jsonschema==4.23.0
make preflight
make test
make bench

# Somente na máquina NVIDIA:
make smoke-gpu
```

Os resultados ficam em `results/`, fora dos commits de código, e relatórios publicados pela CI são agregados. Consulte o [runbook técnico](../../docs/phase7-readiness.md) para detalhes de Fedora/SELinux, Docker, CUDA e troubleshooting.

## Resultado e tarefas futuras

**Concluído:** arquitetura operacional de testes, comparação mock, benchmark de infraestrutura e registros audíveis. **Não concluído:** despacho de `OperationBackend` real, benchmarks por camada executada, dois runs independentes, validação GPU física e avaliação clínica de OSCC. Essas tarefas compõem os gates 3-R..7-R.

**Fontes:** [Fase 7 técnica](../../docs/phase7-readiness.md), [pipeline](../../scripts/phase7_pipeline.py), [testes](../../scripts/test_phase7.py), [plano de refatoração](../../docs/roadmap-refactor-3-7.md).
