# Fase 1 — Ambiente Rust/CUDA e contratos de execução

## Objetivo

Montar uma sandbox reproduzível em que a referência Rust/CPU possa ser testada sem GPU, enquanto kernels CUDA Rust sejam compilados independentemente e possam ser executados na workstation NVIDIA somente quando o runtime físico estiver disponível.

## Implementação, em ordem

1. **Fixar toolchain.** `rust-toolchain.toml` e os contêineres fixam Rust `1.100.0`. O projeto CUDA usa `nvidia/cuda:13.3.0-devel-ubuntu24.04` e `cutile =0.5.0`, com `Cargo.lock` próprios para CPU e GPU.
2. **Separar responsabilidades.** `Dockerfile.cpu` executa o crate `motor_inferencia`; `Dockerfile` contém CUDA; `docker-compose.yml` define `vit-cpu` e o serviço opcional `vit-gpu`. O serviço de GPU não disfarça ausência de driver por fallback CPU.
3. **Escrever contratos matemáticos.** `motor_inferencia/src/operation_contract.rs` define residual, GEMM, softmax, LayerNorm e GELU com checagem de shape, dtype, layout e device. O objetivo nesta fase é validar infraestrutura, não otimizar a matemática.
4. **Adicionar probes isolados de CUDA.** `cuda-kernels/src/main.rs` contém smoke de operações simples para exercitar compilador e integração cuTile. Esses probes não constituem atenção DINOv2 integral.
5. **Proteger dados e volumes.** `.gitignore` exclui pesos, resultados e dados privados; `.env.example` configura `DATA_DIR`/`MODEL_DIR`. Montagens Fedora/SELinux com `:z` podem alterar contextos locais: usar diretórios dedicados.
6. **Automatizar gates.** `scripts/sandbox_preflight.py` verifica arquivos de código/configuração, versões e serviços; testes Python e Rust, rustfmt/Clippy, `docker compose config` e CI CUDA-source completam o provisionamento. `scripts/v1-gpu-acceptance.sh` e `collect_env.sh` foram preparados para uma execução física futura.

## Verificação

```bash
python3 scripts/sandbox_preflight.py --json
python3 -m unittest discover -s scripts -p 'test_sandbox_preflight.py' -v
docker compose --profile gpu config --quiet
cargo test --locked --manifest-path motor_inferencia/Cargo.toml
cargo check --locked --manifest-path cuda-kernels/Cargo.toml
```

O último comando exige toolchain de CUDA compatível. A CI histórica aprovou [CPU/preflight](https://github.com/jhserodio/exploring-vit-algorithms-improvments/actions/runs/45262400561) e [CUDA-source](https://github.com/jhserodio/exploring-vit-algorithms-improvments/actions/runs/45262400586).

## Critérios de fechamento

A fase foi **concluída como configuração/source-ready**: toolchains fixados, contratos, testes, Compose e compilação validados. **GPU-verified não foi demonstrado** apenas pela compilação; requer rodar `make smoke-gpu` na RTX 5070 Ti com logs de driver/runtime.

**Referências:** [PHASE1 original](../../PHASE1.md) · [desenho técnico](../../docs/phase1-design.md).
