# V0 — Baseline DINOv2 Base em Rust/CPU

## Por que esta etapa foi necessária

Uma pesquisa sobre algoritmos de Vision Transformers só é comparável quando a saída original está correta. Antes de medir kernels candidatos, foi construída uma **referência independente em Rust/CPU, FP32** do DINOv2 Base. Não há classificador nem segmentador de câncer: a saída é uma representação visual intermediária.

## Passo a passo executado

1. **Fixar identidade do modelo.** Usou-se `facebook/dinov2-base`, revisão `f9e44c814b77203eaa57a6bdbbd535f21ede1415`, para evitar deriva silenciosa de checkpoint. O arquivo de pesos original recebeu SHA-256 `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841`.
2. **Definir a geometria de entrada.** O pipeline aceita imagem RGB e prepara 518×518 pixels. Com patches 14×14, obtém 37×37 = 1.369 tokens espaciais. O CLS é separado, sem ser confundido com patch.
3. **Implementar o forward CPU.** Foram implementados carregamento dos pesos, projeção de patches, embeddings, blocos Transformer, atenção multi-head, MLP, normalização e residual em `motor_inferencia/src/dinov2.rs`, utilizando os módulos `preprocess.rs` e `spatial.rs`.
4. **Definir as saídas.** A referência retorna `CLS [1,768]`, `patch_tokens [1,1369,768]` e `spatial_map [1,768,37,37]`, preservando a ordem dos 1.370 tokens.
5. **Construir uma comparação independente.** `scripts/fetch_dinov2_checkpoint.py` prepara o checkpoint original; `scripts/compare_dinov2_reference.py` confronta as saídas Rust e Hugging Face sobre a mesma entrada e pesos. Os testes verificam todos os patches e o layout espacial, não apenas CLS.

## Aceitação e evidência

A validação de referência aprovou máximos de `max_abs <= 0.001` e `relative_L2 <= 0.001` para as saídas avaliadas; os desvios numéricos observados foram menores que esses limites. A aceitação foi registrada em [`docs/v0-validation.md`](../../docs/v0-validation.md) e no [workflow V0](../../.github/workflows/v0-dinov2-reference.yml). Esta paridade é específica do checkpoint, FP32 e preprocessing testados.

### Reprodução

```bash
# Consulte o documento V0 para versões/ambiente dos pesos e PyTorch:
python3 scripts/fetch_dinov2_checkpoint.py --help
python3 scripts/compare_dinov2_reference.py --help
cargo test --locked --manifest-path motor_inferencia/Cargo.toml
```

O download de pesos e a comparação pesada exigem dependências e checkpoint específicos; os testes Rust CPU normais não são substitutos da comparação independente HF.

## O que não foi feito

Não se implementou um forward CUDA do modelo completo, um operador otimizado comprovadamente mais rápido nem uma cabeça treinada para OSCC. Esta etapa fornece o **oráculo numérico** que futuras alterações precisarão respeitar.

**Referências:** [V0 histórico](../../PHASE0.md) · [relatório de paridade](../../docs/v0-validation.md).
