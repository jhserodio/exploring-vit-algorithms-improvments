# Fase 6 — Registro e reprodutibilidade de experimentos

Este módulo adiciona **somente instrumentação** para registrar execuções e
comparar identidade das entradas, corretude e resultados do benchmark da Fase 4.
Não executa novos algoritmos ViT, não treina/classifica câncer, não cria nem
republica imagens e máscaras ORCA.

## CLI

```bash
python scripts/phase4_benchmark.py --profile ci-cpu-mock --output results/phase4/a.json
python scripts/phase6_registry.py collect --kind CPU-CI --benchmark results/phase4/a.json --output results/phase6/a
python scripts/phase6_registry.py collect --kind CPU-CI --benchmark results/phase4/a.json --output results/phase6/b
python scripts/phase6_registry.py compare results/phase6/a/*.json results/phase6/b/*.json --output results/phase6/comparison.json
python scripts/phase6_registry.py collect --kind source-only --outcome excluded --reason no_cuda_on_ci --output results/phase6/excluded
python -m unittest discover -s scripts -p 'test_phase6.py' -v
```

O registrador produz um objeto JSON endereçado pelo seu próprio SHA-256,
além de projeções CSV e Markdown. Registros anteriores não são sobrescritos
por novos resultados: o nome do arquivo JSON é o digest do conteúdo.
Em CI somente os metadados de `results/phase6/` são publicados.

## Identidade experimental

O identificador registra Git SHA, Git tree SHA imutável de ORCA, SHA-256
do manifest dos pares ORCA, fixtures de operadores, política de proveniência,
locks, adaptadores, preprocess, workloads, versão de Rust e o identificador
de modelo/checkpoint. A **identificação de revisão do checkpoint NÃO equivale
ao hash dos bytes dos pesos**: o campo `checkpoint_weights_sha256` fica
`null` quando o arquivo de pesos não foi materialmente aferido. O kernel
smoke da Fase 1 é registrado como `phase1-smoke-fixtures-v1`, sem afirmar
que implementa o forward da rede. Seed faz parte do contrato.

O ambiente registra plataforma, arquitetura, CPU e Python. As versões CUDA,
driver e GPU só provêm do relatório de instrumentação CUDA validado;
`source-only` não afirma execução. O tipo `GPU-local` exige um benchmark
válido com eventos reais e metadados de GPU; a CI não falsifica execução.
Registros de falha, OOM e exclusão exigem causa curta sem caminhos.

## Gate de comparação

São bloqueantes alterações nas identidades de arquivos, modelo/checkpoint,
kernel, preprocess, ORCA source tree, seed, tipo, outcome, status/fingerprint
de corretude ou profile do benchmark. Revisões Git diferentes são exibidas
mas não bloqueiam sozinhas: a identidade de inputs pode permanecer igual.
Tempos, hardware CPU e diferenças em razão de latência são **informativos**,
não thresholds frágeis de CI. A comparação não prova equivalência semântica
entre versões de código ou qualidade clínica; novos algoritmos exigirão
testes próprios de corretude.

## Limitações e próximos passos

O registro de ORCA usa hashes pré-existentes, mas não exporta imagens,
máscaras, coordenadas clínicas ou nomes de casos. A licença de redistribuição
e o mapeamento da máscara binária seguem não verificados. A medição efetiva
com RTX 5070 Ti exige execução local e continua pendente. A Fase 7
integrará os comandos operacionais de preflight/bench/smoke.

## Evolução planejada — Fase 6-R (ainda aberta)

A versão 1 continua válida como registro de instrumentação; não
descrever dois registros do **mesmo objeto** como dois benchmarks
independentes. Criar um manifest v2 compatível com v1 para registrar
`experiment_id`, `run_id`, operador, camada, candidato,
código/weights verificados e corretude específica ao experimento real.

As duas medições futuras devem nascer de dois runs, aceitando
latências diferentes. Validações de integridade, corretude e desempenho
devem ser independentes; o status `passed` exige evidência de execução.
Modelos aproximados não exigem digest bit a bit igual, mas orçamento
de erro explícito.

**Aceite:** R6-01..R6-02 no
[plano completo](roadmap-refactor-3-7.md); nenhum item foi
implementado nesta branch de replanejamento.
