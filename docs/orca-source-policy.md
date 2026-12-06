# ORCA — proveniência, classes e condições de uso da sandbox

**Revisão:** 2026-12-06  
**Escopo:** registro documental, não certificação clínica nem concessão de licença.

## Fonte verificável

- Projeto original ORCA: https://sites.google.com/unibas.it/orca/home
- Downloads: https://sites.google.com/unibas.it/orca/download
- Artigo de referência: F. Martino, D. D. Bloisi, A. Pennisi, M. Fawakherji,
  G. Ilardi, D. Russo, D. Nardi, S. Staibano, F. Merolla,
  *Deep Learning-based Pixel-wise Lesion Segmentation on Oral Squamous
  Cell Carcinoma Images*, Applied Sciences 2020, 10(22), 8285.
  DOI https://doi.org/10.3390/app10228285.

O site original disponibiliza conjuntos de 100 amostras de validação
e de teste e exige citação do trabalho. Seu texto anuncia **finalidade
educacional** e ausência de garantia de usabilidade. **Não foi localizada
uma licença explícita que conceda redistribuição irrestrita das imagens
ou de variantes derivadas**. A publicação científica e uma licença
encontrada em repositório de terceiros não substituem autorização
dos detentores dos direitos sobre os dados originais.

## O que sabemos sobre o acervo deste projeto

A pasta `ORCA_512x512/` contém imagens e máscaras PNG de 512×512,
200 pares (100 training e 100 testing). O auditor verificou que todas
as máscaras desta pasta têm valores **0** e **255**, sem tons
intermediários. O artigo de origem descreve anotações contendo
mais classes (região carcinomatosa, região não carcinomatosa e
não tecido). Não temos prova da transformação exata que tornou
as máscaras **binárias** nesta cópia.

Assim, o contrato de software atribui apenas:
- `0`: background do **mask binário** (não equivale a tecido normal);
- `255`: foreground anotado do **mask binário**, *sem afirmar que o
  mapeamento clínico do original foi preservado*.

Não introduzir classe cinza fictícia nem alegar validação
histopatológica do conteúdo sem cotejo com a origem.

A nomenclatura `training/testing` presente no projeto é uma divisão
já fornecida, **não prova identidade com a divisão originalmente
denominada validation/test**. O manifest preserva exatamente os splits
presentes em Git e proíbe reamostragem por tile, pois há dois cores
por caso TCGA em grande parte do acervo.

## Status operacional e decisão de segurança

| Tema | Status |
| --- | --- |
| Inventário de pares e integridade PNG | Verificado por CI |
| Hashes de conteúdo e isolamento de splits TCGA | Verificável por script e manifest |
| Classes efetivas dos pixels da máscara | Verificadas (0/255) |
| Significado clínico exato do foreground binário | **Não confirmado** |
| Processo histórico de resize/binarização | **Não confirmado** |
| Autorização para redistribuir PNGs originais/derivados | **Não confirmada** |
| Coordenadas físicas em WSI / µm/px | **Não disponíveis nesta cópia** |

**Não publicar cópias adicionais, máscaras derivadas ou datasets
novos enquanto a licença não for confirmada.** As 400 imagens já
estão versionadas no repositório público antes da Fase 2:
isso não torna automaticamente sua redistribuição autorizada.
Qualquer mudança de hospedagem ou remoção do Git exige
decisão explícita do responsável pelo repositório.

A [Fase 5](phase5-provenance.md) agora contém **registro
versionado e testes de fail-closed** para direitos,
semântica binária e metadados WSI. A conferência do site
original confirmou declaração de finalidade educacional
e pedido de citação, **mas não uma licença expressa
de redistribuição**. A falta de licença, a origem da
binarização e o significado clínico continuam pendências
de comprovação externa; não se tornam permissões por
termos completado a instrumentação.

## Como reproduzir a auditoria sem exportar imagens

```sh
python3 scripts/audit_orca_dataset.py --dataset ORCA_512x512 --output results/orca-audit.json
python3 scripts/phase2_cli.py verify --manifest experiments/fixtures/orca-manifest.json
```

Logs de CI publicam exclusivamente relatórios agregados.
