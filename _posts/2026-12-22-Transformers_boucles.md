---
title: "UN GUIDE VISUEL SUR LES TRANSFORMERS BOUCLÉS"
categories:
  - NLP
tags:
  - NLP
  - Looped transformers
  - Transformers bouclés
excerpt : "NLP – Explorer une nouvelle loi d'échelle : boucler sur les couches d'un transformer"
header :
    overlay_color: "#1C2A4D"
    teaser : "https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_0.png"
author_profile: false
sidebar:
    nav: sidebar-sample
classes: wide
---

# <span style="color: #FF0000"> **Avant-propos** </span>

Cet article est une traduction de celui de Maarten Grootendorst : [A Visual Guide to Looped Transformers](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-looped-transformers) où en plus de la traduction, nous avons animé les images.  

Maarten est co-auteur des livres *[Hands-On Large Language Models](https://www.llm-book.com/)* et *[An Illustrated Guide to AI Agents](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents)*.  

Dans la suite, le terme anglais *looped transformer* est traduit par « transformer bouclé ». Les trois groupes de couches qui le composent, *prelude*, *core* et *coda*, sont respectivement traduits par « prélude », « cœur » et « coda ».
<br><br><br>
  
# <span style="color: #FF0000"> **Introduction** </span>

Jusqu'à présent, l'amélioration des performances des LLM est passée par deux types de lois d'échelle. Soit on augmente la taille du modèle (par exemple en ajoutant des couches), soit on améliore ses capacités de [raisonnement](https://lbourdois.github.io/blog/nlp/LLM_raisonnement/) (par exemple en lui faisant écrire des chaînes de pensée plus longues et/ou de meilleure qualité).

Le monde de l'*open-source* met désormais en lumière une troisième approche avec la sortie de deux modèles : **[Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/)** de Thinking Machines Lab et **[GLM-5.4](https://www.z.ai/blog/glm-5-4)** de Z.ai.  
Ces deux modèles reposent sur des **transformers bouclés**.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_1.svg)

Avec un transformer bouclé, au lieu de faire passer un *token* à travers une séquence de couches de décodeur toutes différentes, on boucle plusieurs fois sur une même pile de décodeurs.

Explorons à travers plus de 30 illustrations le fonctionnement de ces architectures et ce qui rend les transformers bouclés si particuliers.   
<br><br><br>
  
# <span style="color: #FF0000"> **Qu'est-ce qu'un transformer bouclé ?** </span>

Pour comprendre les transformers bouclés, nous devons d'abord nous pencher sur un [transformer](https://lbourdois.github.io/blog/nlp/Transformer/) décodeur classique. Une fois votre *prompt* tokenisé et les *tokens* convertis en vecteurs, ceux-ci traversent une pile de couches de décodeur toutes distinctes.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_2.svg)

Chaque couche possède ses propres poids et s'exécute l'une après l'autre. C'est une excellente méthode pour faire grossir un modèle : si vous voulez davantage de paramètres, il suffit d'ajouter des couches !

Nous pouvons dérouler cette pile de décodeurs pour montrer comment ils traitent l'information un à un. Chaque décodeur prend l'état caché de la couche précédente, l'affine à l'aide de ses propres poids, puis transmet l'état mis à jour à la couche suivante.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_3.svg)

Empiler des couches n'est cependant pas gratuit. Si nous empilons trop de décodeurs, le modèle demandera tout simplement trop de VRAM pour être utilisé. Avec trop peu de décodeurs, il ne sera pas très performant.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_4.svg)

Cela place la mise à l'échelle dans une position délicate. Si nous continuons d'ajouter des couches, le modèle devient difficile à exécuter. À l'inverse, si nous en réduisons le nombre, les performances baissent.

Un transformer bouclé résout en quelque sorte ces deux problèmes. Il répartit la pile de décodeurs en trois groupes :  
•	**Prélude** : les premiers décodeurs, non bouclés  
•	**Cœur** : une pile intermédiaire de décodeurs bouclés, répétée `R` fois  
•	**Coda** : les derniers décodeurs, non bouclés  

Imaginons un modèle de 8 couches de décodeur réparties ainsi :  
•	**Prélude** (2 couches)  
•	**Cœur** (4 couches)  
•	**Coda** (2 couches)  

Si nous visualisions le parcours d'une seule passe avant à travers ce modèle, cela ressemblerait à ceci :

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_5.svg)

Comme vous pouvez le voir, les trois étapes sont constituées de décodeurs standards. La différence réside dans le nombre de fois où chaque décodeur est exécuté. Les décodeurs extérieurs ne s'exécutent qu'une seule fois, tandis que ceux du milieu sont **bouclés**. Ne pas boucler ces couches extérieures offre généralement un [meilleur compromis](https://arxiv.org/abs/2610.40325) entre vitesse et performance.

Plus précisément :  
•	Les premières couches (prélude) encodent l'information d'entrée.  
•	Les couches intermédiaires (cœur) affinent l'état caché de façon répétée au fil des boucles.  
•	Les dernières couches (coda) transforment l'état affiné en prédiction du *token* suivant.  

Ainsi, les quatre décodeurs de chaque boucle sont exécutés un par un, comme le ferait un transformer classique. Les poids des décodeurs restent fixes tandis que l'état caché évolue à chaque boucle.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_6.svg)

Ce comportement en boucle rappelle beaucoup les [réseaux de neurones récurrents](https://lbourdois.github.io/blog/nlp/RNN-LSTM-GRU-ELMO/) (RNN). Un RNN boucle horizontalement, le long de la séquence, en mettant à jour un état caché *token* après *token*.  
Un transformer bouclé, lui, traite toujours les *tokens* en parallèle grâce à l'auto-attention, mais boucle verticalement, dans la profondeur des décodeurs.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_7.svg)

Les transformers bouclés n'ont toutefois rien de magique ! Boucler trois fois sur une pile de décodeurs demande toujours trois fois plus de calcul qu'une seule exécution de cette pile.

Cela crée un compromis à prendre en compte. Si boucler permet d'économiser la mémoire occupée par les paramètres (VRAM), cela n'économise pas le calcul brut. Les transformers bouclés brillent donc lorsque la mémoire est le facteur limitant. Il reste alors possible de faire grossir le modèle, par exemple en ajoutant davantage de couches distinctes dans le cœur.

Il est intéressant de noter qu'**à VRAM fixée**, un transformer bouclé permet d'obtenir de meilleures performances, puisque les décodeurs stockés peuvent servir plusieurs fois.  
**À FLOPs fixés** (calcul), un transformer classique a tendance à être meilleur. Même si un modèle bouclé effectue le même nombre de passages dans des décodeurs, il possède moins de décodeurs qu'un modèle classique. Ce dernier dispose donc de davantage de paramètres distincts au total.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_8.svg)
<br><br><br>
  
# <span style="color: #FF0000"> **Raisonnement latent** </span>

Maintenant que nous avons des décodeurs bouclés, regardons ce qui se passe réellement pendant ces boucles. Pourquoi voudrait-on utiliser plusieurs fois les mêmes décodeurs ?

La raison tient essentiellement au raisonnement latent. Nous avons constaté à maintes reprises qu'un raisonnement plus long (et de meilleure qualité) tend à mener à une meilleure réponse. Il existe trois façons d'augmenter le raisonnement :  
•	**Chaîne de pensée** (*Chain-of-Thought*) : augmenter le nombre de *tokens* de raisonnement générés avant la réponse finale.  
•	**Raisonnement dans l'espace latent** : utiliser des vecteurs latents comme substitut au raisonnement et augmenter le nombre d'états cachés.  
•	**Transformer bouclé** : boucler sur des décodeurs pour consacrer davantage de calcul au traitement de l'entrée.  

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_9.svg)

La [chaîne de pensée](https://lbourdois.github.io/blog/nlp/LLM_raisonnement/) passe à l'échelle en allongeant la séquence de *tokens* générée par le modèle, tandis que les approches de raisonnement dans l'espace latent (comme [Coconut](https://arxiv.org/abs/2412.06769)) réinjectent des états cachés continus comme *embeddings* d'entrée suivants. Les transformers bouclés, eux, gardent une longueur de séquence fixe et itèrent à l'intérieur d'une seule étape de génération.

Alors… que se passe-t-il dans l'état caché au fil de ces boucles répétées ?

Des travaux ([Giannou et al.](https://arxiv.org/abs/2301.13196), [Yang et al.](https://arxiv.org/abs/2311.12424) et [Fan et al.](https://arxiv.org/abs/2409.15647)) ont montré que ces boucles se comportent comme des algorithmes d'affinage itératif. Elles permettent aux couches d'attention et *feed-forward* de pondérer le contexte plusieurs fois afin d'affiner continuellement la distribution du *token* suivant.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_10.svg)

Dans cet exemple, à l'issue de la boucle 1, les probabilités restent dispersées entre différents *tokens* : la confiance est relativement faible. Mais au fil des boucles, la confiance du modèle dans sa réponse augmente nettement. C'est un peu comme si l'on ajoutait des décodeurs pour affiner la réponse !

Si cela peut améliorer les performances, cela ne change en revanche rien aux connaissances contenues dans les paramètres du modèle. Après tout, le modèle ne grossit pas. On distingue ainsi la **capacité de connaissances** de la **manipulation des connaissances**.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_11.svg)

Les boucles supplémentaires améliorent les performances, mais n'ajoutent pas les faits mémorisés qu'apporterait une augmentation du nombre total de paramètres. Par conséquent, les *benchmarks* fondés sur les connaissances, comme SimpleQA, ne tirent aucun bénéfice des boucles. Celles-ci brillent surtout dans les tâches qui demandent de manipuler les connaissances.

Ce qui rend les boucles particulièrement intéressantes, c'est qu'on peut choisir combien de fois boucler sur un ensemble donné de décodeurs (le cœur). Cela offre un moyen d'augmenter le calcul au moment de l'inférence (*test-time compute*) simplement en bouclant davantage.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_12.svg)

Autre avantage appréciable : les boucles permettent une sortie anticipée (*early exit*) pour les *tokens* très faciles à prédire. Les textes contiennent souvent des mots passe-partout comme « le » ou « ce », sur lesquels le modèle n'a pas besoin de réfléchir longtemps. Les boucles permettent de s'arrêter plus tôt lorsque le modèle est sûr de sa prédiction. Cette idée a été explorée dans des articles comme **[ACT](https://arxiv.org/abs/1603.08983)**, **[Ouro](https://arxiv.org/abs/2510.25741)** et **[Mixture-of-Recursions](https://arxiv.org/abs/2507.10524)** (MoR).

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_13.svg)

Les *tokens* faciles du *prompt* sortent après une seule boucle, tandis que les positions plus difficiles continuent d'itérer dans les décodeurs bouclés partagés avant de produire la réponse finale.
<br><br><br>
  
# <span style="color: #FF0000"> **La boucle** </span>

Boucler quelques fois sur un ensemble de décodeurs et s'en tenir là semble simple. Mais, comme on pouvait s'y attendre, ce n'est pas si simple.

Un gros inconvénient d'un bouclage naïf est l'explosion des activations. Lorsqu'on boucle sur des ensembles de décodeurs, les activations des états cachés peuvent s'amplifier très rapidement. L'état caché dérive alors peu à peu hors de la distribution. Après tout, un modèle classique a été entraîné avec une seule séquence de couches. Boucler déstabilise ce flux d'états cachés successifs.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_14.svg)

En 2025, [Geiping et al.](https://arxiv.org/abs/2502.05171) ont popularisé ce qu'on appelle une « **ancre** » (*anchor*). Cette ancre réutilise la sortie du prélude (les premiers décodeurs) au début de chaque boucle afin que les états cachés restent ancrés. Réinjecter la sortie du prélude aide à stabiliser les petits modèles.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_15.svg)

Ce n'était toutefois pas une solution parfaite. Les couches suivantes subissent encore un certain « choc » si l'on ne stabilise pas ce qui se passe pendant les boucles.
<br><br>

## <span style="color: #FFBF00"> **Inkling 2 Mini** </span>

[Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) s'appuie sur cette idée de redémarrage depuis le prélude pour franchir la boucle.

Pour comprendre comment ses boucles partagent l'information, nous avons d'abord besoin d'une brique récente appelée **[Block Attention Residuals](https://arxiv.org/abs/2603.15031)** (Block AttnRes).

Dans un transformer classique, chaque décodeur possède une connexion résiduelle (`+`) qui ajoute directement son entrée à l'état caché qu'il produit en sortie. Cette connexion facilite la propagation des gradients à travers le modèle sans trop les modifier. Cependant, avec suffisamment de couches, les sorties des premières couches finissent par être diluées.

Les **résidus d'attention** (*attention residuals*) sont une autre façon de gérer ces connexions résiduelles. Au lieu de simplement additionner les sorties précédentes avec le même poids, chaque décodeur utilise une attention *softmax* pour les pondérer. À l'aide d'un vecteur de requête appris, il examine les états cachés antérieurs et calcule des poids d'attention par *token* pour décider quelle part de chaque sortie antérieure conserver.

Faire cela pour chaque décodeur peut vite devenir coûteux. Les **Block Attention Residuals** regroupent donc les décodeurs en blocs et n'effectuent cette pondération qu'une fois par bloc plutôt que pour chaque décodeur.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_16.svg)

Inkling 2 Mini boucle trois fois sur ses 12 décodeurs centraux (le cœur) et utilise les **Block Attention Residuals** pour transmettre l'information d'une boucle à la suivante.

Comme avec l'ancrage au prélude, chaque boucle repart de la sortie du prélude au lieu de reprendre la sortie finale brute de la boucle précédente. La différence réside dans la manière dont l'information de la boucle précédente entre en jeu : pendant la boucle 1, les Block Attention Residuals sauvegardent la sortie de chaque bloc de décodeurs. Lors de la boucle 2, ces sorties sauvegardées sont transmises latéralement à chaque décodeur bouclé, plutôt que d'être ajoutées une seule fois avant le début de la boucle.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_17.svg)

À l'intérieur de chaque décodeur bouclé, le modèle ne fusionne pas ces sorties sauvegardées en un unique vecteur partagé. Chaque décodeur mélange plutôt son état caché courant (`x`) avec les sorties de blocs sauvegardées lors de la boucle précédente (`m`), séparément pour **Q**, **K**, **V** et le bloc de **[mélange d'experts](https://lbourdois.github.io/blog/MoE/)** (MoE).

Chacun de ces quatre chemins possède sa propre porte de rang faible (rang 64). Chaque porte est fermée au début de l'entraînement et s'ouvre progressivement à mesure que le modèle apprend de quelle quantité d'information de la boucle précédente il a besoin.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_18.svg)

Chaque porte effectue plusieurs calculs. Elle commence par compresser les deux états cachés (`x` et `m`) pour limiter le nombre de paramètres. Elle les reprojette ensuite vers la dimension d'origine sous la forme de deux vecteurs de contrôle (`f` et `g`). Ce sont ces vecteurs qui commandent l'ouverture et la fermeture des portes en mélangeant les entrées : `(1 - f)x + gm`.

Au début de l'entraînement, `f` et `g` valent 0 : la porte est donc fermée (`1x + 0m = x`) et aucune information des boucles précédentes ne passe. Cela évite le « choc d'activation » et permet au modèle d'ouvrir progressivement ces portes pour mélanger l'état caché courant avec l'information de la boucle précédente.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_19.svg)

Il y a une bonne raison de donner au bloc de mélange d'experts sa propre porte. Lorsqu'un routeur voit des états cachés similaires d'une boucle à l'autre, il a tendance à choisir exactement les mêmes experts à chaque fois. Avec une porte dédiée, l'entrée du bloc MoE change d'une boucle à l'autre, ce qui active d'autres experts.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_20.svg)
<br><br>

## <span style="color: #FFBF00"> **GLM-5.4** </span>

[GLM-5.4](https://www.z.ai/blog/glm-5-4) adopte une approche différente pour franchir la boucle.

Plutôt que d'utiliser la sortie du prélude, il s'appuie sur de petites portes qui décident dans quelle mesure l'état caché d'un *token* donné est mis à jour. Appelées **portes de mise à jour par *token*** (*Per-Token Update Gates*), elles fonctionnent de manière dynamique selon la boucle en cours. Pendant la boucle 1, le contexte se construit lentement, avec de faibles modifications des états cachés, tandis que les boucles suivantes autorisent des modifications plus importantes sur les problèmes difficiles.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_21.svg)

Ces trois approches (ancrage au prélude, Block Attention Residuals avec portes de rang faible, et portes de mise à jour par *token*) résolvent le même type de problème. Sans elles, l'ajout de boucles finirait par pousser les activations complètement hors de la distribution. L'idée est qu'une forme de régulation (ici, l'ancrage ou les portes) finit par amener les états cachés vers un meilleur état. À ce sujet, l'article *[Deep Equilibrium Models](https://arxiv.org/abs/1909.01377)* vaut la lecture : il explore cette idée d'une cible (un état caché donné) que l'on atteint progressivement en augmentant le nombre de couches.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_22.svg)

Une fois que la taille de ces pas tend vers zéro, la représentation a convergé vers la réponse et les boucles supplémentaires n'apportent plus grand-chose.

Mettre les trois approches côte à côte rend les différences plus évidentes :

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_23.svg)
<br><br><br>
  
# <span style="color: #FF0000"> **Cache KV** </span>

Même une fois les activations et le routage MoE stabilisés, il reste un goulot d'étranglement majeur avec les transformers bouclés : le cache KV.

Les transformers classiques accélèrent la génération en mettant en cache les tenseurs de clés (*Keys*) et de valeurs (*Values*), de sorte que les *tokens* passés n'aient jamais à être recalculés. Or, dans un transformer bouclé, l'état caché change à chaque passage dans les décodeurs bouclés. Chaque boucle produit donc des clés et des valeurs différentes.  
Stocker un cache distinct par boucle demanderait par conséquent beaucoup de mémoire !

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_24.svg)

Avec un *prompt* court, ce n'est évidemment pas vraiment un problème. Mais Inkling 2 Mini comme GLM-5.4 disposent de fenêtres de contexte d'un million de *tokens* ! Tripler un cache KV d'un million de *tokens* n'est pas franchement idéal pour la mémoire…
<br><br>

## <span style="color: #FFBF00"> **Inkling 2 Mini** </span>

Thinking Machines Lab utilise une attention hybride pour réduire la taille du cache KV et compenser ces multiples boucles. Dans chaque boucle, seules 2 couches utilisent une attention globale, tandis que 10 couches d'attention locale (fenêtre glissante de 1 024 *tokens*) assurent l'essentiel du traitement.

Avec un ratio de 5:1 entre attention locale et globale, le cache KV de chaque boucle n'a pas besoin d'être aussi volumineux que si chaque couche utilisait une attention globale.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_25.svg)
<br><br>

## <span style="color: #FFBF00"> **GLM-5.4** </span>

Contrairement à Inkling 2 Mini, GLM-5.4 combine la *Multi-head Latent Attention* (MLA) et la *DeepSeek Sparse Attention* (DSA) dans ses couches d'attention. De plus, c'est un modèle bien plus profond, avec 28 couches bouclées dans son cœur contre 12 pour Inkling 2 Mini. Stocker un cache global distinct par boucle sur ces 28 couches devient vite coûteux.

Au lieu de stocker deux caches KV globaux, Z.ai utilise un cache hybride dans lequel la boucle 2 réutilise directement la boucle 1. Lors de la boucle 2, le modèle lit à la fois le cache KV global compressé et les indices exacts de l'attention DSA générés pendant la boucle 1. Cela évite toute réindexation, qui peut être coûteuse. La boucle 2 écrit ensuite ses propres entrées KV dans une fenêtre glissante locale, si bien que seuls les *tokens* récents doivent être ajoutés.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_26.svg)

L'idée sous-jacente est que les caches KV des différentes boucles se recoupent. La boucle 2 n'a donc besoin d'ajouter qu'une petite fenêtre glissante locale de mémoire KV au lieu de dupliquer l'intégralité du cache global. Cette fenêtre locale compte en pratique : réutiliser seul le cache de la boucle 1 dégrade la qualité, car les *tokens* proches ont besoin de clés et de valeurs mises à jour, alors que l'associer à une petite fenêtre locale par boucle permet de [récupérer l'essentiel de cette perte](https://arxiv.org/abs/2610.40325).

Les mettre côte à côte aide à comprendre leurs différences :

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_27.svg)
<br><br>

## <span style="color: #FFBF00"> **Autres approches** </span>

D'autres travaux récents vont encore plus loin dans la réduction du cache KV. **[Mixture-of-Recursions](https://arxiv.org/abs/2507.10524)** (MoR) ne met en cache les clés et valeurs que pour les *tokens* routés vers des boucles plus profondes, tandis que **[Dory1.0-4B](https://arxiv.org/abs/2611.03998)** de NVIDIA ne conserve que le cache KV de la **dernière boucle**, si bien que la mémoire reste constante qu'il y ait une, deux ou quatre boucles.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_28.svg)

Les deux approches gardent un cache KV réduit. Mixture-of-Recursions n'a besoin d'emplacements supplémentaires que pour les *tokens* qui restent dans la boucle, tandis que Dory1.0-4B abandonne simplement les caches précédents.
<br><br><br>
  
# <span style="color: #FF0000"> **Entraînement** </span>

Avec des boucles « sans choc » et des caches KV efficaces, nous avons déjà bien avancé dans notre exploration des transformers bouclés ! Il manque cependant encore une pièce du puzzle : l'entraînement.  
Comment entraîne-t-on concrètement un transformer bouclé ?
<br><br>

## <span style="color: #FFBF00"> **Inkling 2 Mini** </span>

Thinking Machines Lab a entraîné Inkling 2 Mini entièrement à partir de zéro. Avant l'entraînement, les portes de rang 64 vues précédemment sont initialisées à zéro. Puis, pendant l'entraînement, elles s'ouvrent progressivement pour que les boucles ne « choquent » pas le modèle.

Après ce pré-entraînement, l'équipe a retiré une part importante des experts (passant de 384 à 128). L'objectif était d'obtenir un modèle plus petit, aussi performant que le modèle enseignant, mais plus rapide. Pour compenser cet élagage, elle a utilisé 1 000 milliards de *tokens* de distillation (issus de l'enseignant). Enfin, l'entraînement s'est conclu par un *fine-tuning* supervisé et de l'apprentissage par renforcement, comme pour tout post-entraînement classique.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_29.svg)
<br><br>

## <span style="color: #FFBF00"> **GLM-5.4** </span>

GLM-5.4 a, lui, complètement évité de pré-entraîner un modèle bouclé à partir de zéro !  
Z.ai est parti d'un *checkpoint* déjà entraîné de GLM-5. Ce modèle compte 78 couches, et ce sont les 28 couches du milieu qui ont été bouclées pendant l'entraînement. En poursuivant l'entraînement à partir d'un modèle de base, l'essentiel du coûteux pré-entraînement est déjà fait. Comme nous l'avons vu, les boucles servent surtout à améliorer les performances, pas les connaissances. Z.ai semble avoir pris cela au pied de la lettre en reportant les boucles aux dernières étapes de l'entraînement.

En bouclant ces 28 couches centrales, le nombre de couches effectives du modèle passe de 78 à 106. En pratique, les deux modèles ont pourtant le même nombre de couches réelles (78).

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_30.svg)
<br><br><br>
  
# <span style="color: #FF0000"> **Conclusion** </span>

Faisons le bilan de ce que nous ont appris ces transformers bouclés.

Les poids d'Inkling 2 Mini étant ouverts, le modèle est particulièrement intéressant puisqu'on peut regarder ce qui se passe à l'intérieur. Bien qu'il compte 24 couches de décodeur, son cœur étant bouclé trois fois, il utilise en pratique 48 couches. Il en utilise d'ailleurs autant que son équivalent non bouclé, Inkling 2 Small, qui compte près de 600 milliards de paramètres pour une profondeur de 48 couches !

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_31.svg)

GLM-5.4, quant à lui, peut être comparé à ce qui est essentiellement la même architecture : GLM-5 Base. Il conserve ses 78 couches mais boucle deux fois sur les couches centrales (le cœur), ce qui porte le nombre de couches effectives à 106.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Transformers_boucles/image_32.svg)

Ce qui rend les boucles si prometteuses, c'est qu'elles ne remplacent pas les lois d'échelle existantes (voir [Un guide visuel sur les LLM avec raisonnement](https://lbourdois.github.io/blog/nlp/LLM_raisonnement/)) mais introduisent une sorte de nouvelle loi d'échelle : simplement augmenter le nombre de boucles.  
Les transformers bouclés améliorent les performances sans nécessiter davantage de VRAM, ce qui est particulièrement utile pour tous ceux qui disposent d'une VRAM limitée !
<br><br><br>
  
# <span style="color: #FF0000"> **Références** </span>

- *[A Visual Guide to Looped Transformers](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-looped-transformers)* de Maarten GROOTENDORST (2026)
- *[An Illustrated Guide to AI Agents](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents)* de Jay ALAMMAR et Maarten GROOTENDORST (2026)
- *[Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/)* de Thinking Machines Lab (2026)
- *[GLM-5.4: Toward Generalized Coding with Our First Loop Transformer](https://www.z.ai/blog/glm-5-4)* de Z.ai (2026)
- *[How to Loop Your Transformer: Loop Scaling, Specialization, and Parallel Inference](https://arxiv.org/abs/2610.40325)* de Chanakya EKBOTE, Artidoro PAGNONI, Devendra Singh SACHAN, Shruti BHOSALE, Mike LEWIS, Maryam FAZEL-ZARANDI, Shashank RAJPUT et Sujan Kumar GONUGONDLA (2026)
- *[Training Large Language Models to Reason in a Continuous Latent Space](https://arxiv.org/abs/2412.06769)* de Shibo HAO, Sainbayar SUKHBAATAR, DiJia SU, Xian LI, Zhiting HU, Jason WESTON et Yuandong TIAN (2024)
- *[Looped Transformers as Programmable Computers](https://arxiv.org/abs/2301.13196)* de Angeliki GIANNOU, Shashank RAJPUT, Jy-yong SOHN, Kangwook LEE, Jason D. LEE et Dimitris PAPAILIOPOULOS (2023)
- *[Looped Transformers are Better at Learning Learning Algorithms](https://arxiv.org/abs/2311.12424)* de Liu YANG, Kangwook LEE, Robert NOWAK et Dimitris PAPAILIOPOULOS (2023)
- *[Looped Transformers for Length Generalization](https://arxiv.org/abs/2409.15647)* de Ying FAN, Yilun DU, Kannan RAMCHANDRAN et Kangwook LEE (2024)
- *[Adaptive Computation Time for Recurrent Neural Networks](https://arxiv.org/abs/1603.08983)* de Alex GRAVES (2016)
- *[Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/abs/2510.25741)* de Rui-Jie ZHU, Zixuan WANG, Kai HUA, Tianyu ZHANG, Ziniu LI, Haoran QUE, Boyi WEI, Zixin WEN, Fan YIN, He XING, Lu LI, Jiajun SHI, Kaijing MA, Shanda LI, Taylor KERGAN, Andrew SMITH, Xingwei QU, Mude HUI, Bohong WU, Qiyang MIN, Hongzhi HUANG, Xun ZHOU, Wei YE, Jiaheng LIU, Jian YANG, Yunfeng SHI, Chenghua LIN, Enduo ZHAO, Tianle CAI, Ge ZHANG, Wenhao HUANG, Yoshua BENGIO et Jason ESHRAGHIAN (2025)
- *[Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation](https://arxiv.org/abs/2507.10524)* de Sangmin BAE, Yujin KIM, Reza BAYAT, Sungnyun KIM, Jiyoun HA, Tal SCHUSTER, Adam FISCH, Hrayr HARUTYUNYAN, Ziwei JI, Aaron COURVILLE et Se-Young YUN (2025)
- *[Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171)* de Jonas GEIPING, Sean MCLEISH, Neel JAIN, John KIRCHENBAUER, Siddharth SINGH, Brian R. BARTOLDSON, Bhavya KAILKHURA, Abhinav BHATELE et Tom GOLDSTEIN (2025)
- *[Attention Residuals](https://arxiv.org/abs/2603.15031)* de Kimi Team, Guangyu CHEN, Yu ZHANG, Jianlin SU, Weixin XU, Siyuan PAN, Yaoyu WANG, Yucheng WANG, Guanduo CHEN, Bohong YIN, Yutian CHEN, Junjie YAN, Ming WEI, Y. ZHANG, Fanqing MENG, Chao HONG, Xiaotong XIE, Shaowei LIU, Enzhe LU, Yunpeng TAI, Yanru CHEN, Xin MEN, Haiqing GUO, Y. CHARLES, Haoyu LU, Lin SUI, Jinguo ZHU, Zaida ZHOU, Weiran HE, Weixiao HUANG, Xinran XU, Yuzhi WANG, Guokun LAI, Yulun DU, Yuxin WU, Zhilin YANG et Xinyu ZHOU (2026)
- *[Deep Equilibrium Models](https://arxiv.org/abs/1909.01377)* de Shaojie BAI, J. Zico KOLTER et Vladlen KOLTUN (2019)
- *[Dory1.0-4B: A Looped Normalized-GPT](https://arxiv.org/abs/2611.03998)* de Maxim FISHMAN, Simeng SUN, Shantanu ACHARYA, Faisal LADHAK, Brian CHMIEL, Santiago AKLE SERANO, Ron BANNER, Boris GINSBURG et Krishna C. PUVVADA (2026)
<br><br><br>
  
# <span style="color: #FF0000"> **Citation** </span>

```
@inproceedings{Transformers_boucles_blog_post,
author = {Loïck BOURDOIS},
title = {Un guide visuel sur les transformers bouclés},
year = {2026},
url = {https://lbourdois.github.io/blog/nlp/Transformers_boucles/}
}
```

