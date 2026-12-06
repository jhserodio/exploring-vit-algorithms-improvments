# Fase 7 — Sandbox pronta para receber experimentos

**Escopo:** integração operacional de ambiente, fixtures numéricas, adaptadores
mock, gates, benchmark, proveniência e registro da Fase 6. Não há novos
algoritmos matemáticos, treinamento, inferência clínica ou segmentação.

## Comandos de entrada

| Comando | Host necessário | Efeito |
| --- | --- | --- |
| `make preflight` | Python 3.11+, Docker Compose | contratos offline; verifica sintaxe/config; **não executa GPU** |
| `make test` | Python 3.11+, Rust/Cargo 1.100.0 | testes Python (fases 1–7), Rust CPU, fmt e Clippy |
| `make bench` | Python 3.11+ | Phase 4 A/B CPU e Phase 7 e2e: baseline, mock correto e mock incorreto |
| `make smoke-gpu` | workstation NVIDIA, driver, CUDA/nvcc, Rust, Python CUDA/PyTorch | probes CUDA **reais**, eventos GPU, logs e registro GPU-local |

Para executar `make test` localmente, instale a mesma dependência
versionada exigida pelos schemas da Fase 5:

```bash
python3 -m pip install jsonschema==4.23.0
```

**Regra de aceitação:** `make test` + `make bench` passam no
CI Linux CPU, `cuda-source` compila CUDA 13.3 sem GPU e o plugin
`mock_corrupt_first` é rejeitado. Nada disso comprova execução na
RTX 5070 Ti. `experiment-ready` descreve o harness, não hardware verificado.

## Pipeline de integração

```text
Config e SHA-256 (ORCA lock, fixtures, adapters, preprocess, Git)
                   |
         AdapterRegistry / CPU oracle
                   |
          GEMM 4x3 numeric fixture
                   |
    baseline      identity      corrupt_first
       PASS         PASS             REJECT
                   |
          Phase 4 real CPU A/B
          (checksum + sleep mock)
                   |
     Phase 6 content-addressed registry
                   |
       JSON summary -> CI artifact
```

`scripts/phase7_pipeline.py` utiliza a mesma matriz numérica de
conformidade da Fase 3; verifica o erro do candidato
`mock_corrupt_first` pelo comparador real, não por hardcode de sucesso.
O benchmark cronometrado utiliza a fixture CPU da Fase 4,
**não** é benchmark do GEMM/ViT. Os hashes do manifest ORCA são
incluídos no registro, sem ler, alterar ou copiar os pixels neste fluxo.
O sumário publicado contém apenas hashes e status.

```bash
make preflight
make test
make bench
python3 scripts/phase7_pipeline.py --output results/phase7
```

Resultados detalhados ficam em `results/` (ignorado pelo Git).
O output endereçado por SHA-256 é imutável no registrador da Fase 6.

## Fedora + RTX 5070 Ti (Blackwell / sm_120): runbook real

Primeiro execute **na workstation que contém a GPU**, fora da CI:

```bash
nvidia-smi
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader
nvcc --version
cargo --version
python3 -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
docker info
docker compose --profile gpu config --quiet
```

O toolkit de build da sandbox foi fixado em CUDA **13.3** e a
toolchain em Rust **1.100.0**. Verifique com `nvidia-smi` se o
driver host suporta o CUDA runtime em uso, se a RTX 5070 Ti está
enumerada e se o compute capability é 12.0 (`sm_120`).
`nvidia-smi` exibe capacidade máxima suportada pelo driver;
isso não substitui o `nvcc --version` do toolkit instalado.

No Fedora, antes de usar Compose com acesso à GPU:

```bash
nvidia-container-cli --version
docker info
docker compose --profile gpu config --quiet
# Após instalar/configurar NVIDIA Container Toolkit e reiniciar Docker:
docker compose --profile gpu run --build --rm vit-gpu
```

Se a GPU aparece no host mas não no container, examine a configuração
do NVIDIA Container Toolkit, a integração com Docker, as regras do
driver e o runtime Docker. Não desabilite SELinux como primeiro passo;
o Compose atual usa `:z`, que pode relabelar volumes host mesmo em
montagens read-only. Use diretórios `DATA_DIR`/`MODEL_DIR`
dedicados sem dados de pacientes; não monte arquivos privados
somente para executar probes. Se `nvcc` não existir no host, o
script nativo `make smoke-gpu` falha; Compose é uma alternativa
se tiver CUDA 13.3 e o toolkit NVIDIA configurados.

Execute o gate local completo:

```bash
make smoke-gpu
# ou com diretório próprio para logs:
bash scripts/v7-gpu-readiness.sh results/phase7/gpu-local
```

O script rejeita ausência de `nvidia-smi`, `nvcc`, `cargo`
ou Python e delega aos scripts existentes de smoke Rust CUDA
e de benchmark CUDA-event (com H2D/kernel/D2H reais).
Somente após ambos passarem coleta um registro
`GPU-local` da Fase 6. Logs e hardware IDs ficam locais,
em `results/`, e não são publicados na CI.
O CUDA add/copy e os kernels smoke não são forward DINOv2 completo.

Se ocorrer erro:
- **Driver ausente ou GPU não listada:** verifique módulo NVIDIA,
  driver Blackwell e compatibilidade do host.
- **`nvcc` não encontrado:** instale toolkit compatível ou use
  build de GPU via container; não substitua temporizadores CPU.
- **`torch.cuda.is_available() == False`:** confira se o PyTorch
  instalado possui suporte CUDA compatível e se a GPU é visível.
- **JIT/compilação `sm_120` falha:** compare o compilador/toolkit,
  driver e `cutile =0.5.0`; capture os logs originais.
- **OOM ou problema de eventos CUDA:** preserve causa e falhe
  explicitamente; não apresente benchmark parcial como aprovado.
- **`GPU-local` inexistente:** apenas `source-ready` foi
  demonstrado, não `gpu-verified`.

## Checklist para futuras branches científicas

1. Criar **nova branch** para cada hipótese; não desenvolver o
   algoritmo junto com a infraestrutura de mocks.
2. Congelar entradas, pré-processamento, seed, checkpoint real e
   hashes de pesos quando os pesos estiverem disponíveis.
3. Isolar ORCA original (200 pares) e respeitar a política de
   origem e de redistribuição; não presumir classes clínicas.
4. Registrar o candidato por operador/adapter, nunca usar
   fallback CPU oculto para solicitações GPU.
5. Passar primeiro pela paridade com o oráculo e pelos testes
   espaciais; qualquer regressão de tokens é rejeição.
6. Medir repetições AB/BA reais no mesmo hardware com A/B pareado,
   warmup e eventos CUDA quando aplicável.
7. Salvar hashes, ambiente, status negativo, exclusões/OOM e
   relatórios JSON/CSV/Markdown; publicar só dados agregados.
8. Diferenciar resultados **numéricos**, ganhos de tempo de
   infraestrutura e futura eficácia clínica (não medida aqui).

## Estados finais

- `source-ready`: código-fonte GPU foi compilado.
- `sandbox-config-ready`: configuração e preflight estão corretos.
- `experiment-ready`: pipeline de mocks e relatórios de testes
  pronto para **futuras** branches de experimentação.
- `gpu-verified`: **somente** execução local real dos kernels
  na workstation NVIDIA e logs preservados.
- Qualidade clínica, novos algoritmos e forward GPU completo:
  **não implementados** nesta branch.

## Evolução planejada — Fase 7-R (ainda aberta)

O fluxo atual `phase7_pipeline.py` prova
`GEMM mock 4×3 → identidade/corrupção → checksum/sleep → registro`.
Não prova injeção em forward real ou speedup ViT.
O fechamento R7 exige E2E de checkpoint DINOv2 real com operador
selecionado na rede, trace/erros de CLS e patches, benchmark da
operação realmente executada e manifest versionado da F6-R.

Retém `make preflight/test/bench/smoke-gpu` e acrescentará
comando pesado de referência CPU; CUDA compilado não deve se tornar
automaticamente `gpu-verified`. Testes completos de V0/F2
precisam rodar com alterações em dispatcher/backend.

**Aceite:** R7-01..R7-03 no
[plano completo](roadmap-refactor-3-7.md). A fase 7 histórica
continua concluída como **sandbox-ready**, não
`algorithm-experiment-ready`.
