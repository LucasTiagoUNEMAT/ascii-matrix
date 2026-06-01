# Fase 2 - Otimizacoes e correcoes

Este documento registra as melhorias aplicadas na fase 2 do projeto, com foco em desempenho, precisao visual, estabilidade e limpeza geral.

## Melhorias aplicadas

- Pipeline ASCII: `frame_to_ascii` agora permite pular a conversao e o resize da grade RGB quando o modo de cor nao precisa de cor dinamica. Isso reduz trabalho por frame nos modos `green`, `red` e `blue`.
- Renderizacao ASCII: o renderer aceita `color_grid=None` e preserva o caminho rapido por linhas em cores fixas. O efeito `scanlines` em cor fixa tambem passou a usar a intensidade para escurecer corretamente as linhas.
- Janela redimensionavel: o canvas agora e escalado e centralizado quando a janela muda de tamanho, preservando a proporcao do grid em vez de ficar preso no canto superior esquerdo.
- Efeitos Matrix: os perfis `fast`, `balanced`, `quality` e `ultra` passaram a ter custos diferentes de segmentacao. O modo `live` agora evita enfileirar varias segmentacoes simultaneas e ignora resultados antigos apos troca/reset de mascara.
- Efeitos Matrix: a mascara da pessoa agora usa resolucao automatica por perfil (`fast` 288px, `balanced` 384px, `quality` 512px, `ultra` frame inteiro), suavizacao temporal adaptativa no alfa e um trimap mais seletivo. O nucleo de alta confianca fica opaco, mas areas incertas perto da mao/dedos ficam mais transparentes em vez de preencher fundo como pessoa.
- Efeitos Matrix: o perfil `ultra` calcula o alfa no tamanho final do canvas, usa escala suave do video e aplica um refinamento GrabCut guiado pelo frame original. Isso custa mais CPU, mas reduz bordas pixelizadas e melhora a separacao visual perto de maos/cabelo.
- Efeitos Matrix: o fechamento morfologico foi removido dos perfis para preservar vaos entre dedos e reduzir halos de fundo real em volta da mao.
- Interface: a tecla `M` alterna o perfil Matrix em tempo real entre `fast`, `balanced`, `quality` e `ultra`; o HUD mostra o perfil ativo para comparar precisao e desempenho sem reiniciar o app.
- Efeitos Matrix: o brilho da chuva usa a intensidade como alfa por celula, preservando o rastro/fade sem voltar ao custo de desenhar cada caractere individualmente.
- Ciclo de efeitos: ao sair dos efeitos Matrix, o segmentador MediaPipe e fechado para liberar recurso nativo. Ao entrar novamente, o contador do efeito e reiniciado.
- Exportacao PNG/SVG: diretorios de saida sao criados automaticamente, timestamps usam microssegundos para evitar colisao de nomes e a fonte e cacheada.
- Gravacao MP4: a fonte nao e mais carregada a cada frame, o gravador valida dimensoes, falha cedo se o `VideoWriter` nao abrir e `stop()` ficou idempotente.
- Higiene do projeto: foi adicionado `.gitignore` para cache Python, ambiente virtual e arquivos gerados por exportacao/gravacao.

## Validacao recomendada

Com a camera disponivel:

```powershell
python main.py --profile
python main.py --effect matrix_bg --profile
python main.py --effect matrix_person --matrix-quality quality --profile
python main.py --effect matrix_bg --matrix-quality quality --segment-mode live --profile
python main.py --effect matrix_bg --matrix-quality ultra --profile
```

Durante o teste manual, validar:

- `P`, `E`, `C`, `+`, `-`, `S`, `V`, `R`, `W` e `Q`.
- `M` durante `matrix_bg`/`matrix_person`, verificando a troca de perfil no HUD e o recarregamento do segmentador.
- Exportacao de PNG/SVG sem sobrescrever arquivos anteriores.
- Inicio/parada de gravacao sem erro.
- Troca entre `matrix_bg`, `matrix_person` e efeitos comuns sem travamento.
- Redimensionamento da janela mantendo a imagem visivel e proporcional.

## Validacao automatizada feita

- Importacao das dependencias principais: OpenCV, NumPy, Pygame, Pillow, svgwrite e MediaPipe.
- Compilacao Python com `python -m compileall -q .`.
- Smoke test com frame sintetico cobrindo pipeline ASCII, renderer Pygame em modo dummy, efeitos Matrix em modo `image`, exportacao PNG/SVG e gravacao MP4 em diretorio temporario.
