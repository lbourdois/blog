---
title: "UN GUIDE VISUEL SUR LES HARNAIS D'AGENTS"
categories:
  - NLP
tags:
  - NLP
  - Agents
excerpt : "NLP – Explorer ce qui transforme un LLM en agent"
header :
    overlay_color: "#1C2A4D"
    teaser : "https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_0.png"
author_profile: false
sidebar:
    nav: sidebar-sample
classes: wide
---

# <span style="color: #FF0000"> **Avant-propos** </span>

Cet article est une traduction de celui de Maarten Grootendorst : [A Visual Guide to Agent Harnesses](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-agent-harnesses) où en plus de la traduction, nous avons animés les images.  

Maarten est co-auteur des livres *[Hands-On Large Language Models](https://www.llm-book.com/)* et *[An Illustrated Guide to AI Agents](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents)*.  

Dans la suite, le terme anglais *harness* est traduit par « harnais ».
<br><br><br>
  
# <span style="color: #FF0000"> **Introduction** </span>

Tous les harnais d'agents ne se valent pas. Des harnais comme [Pi](https://github.com/earendil-works/pi), [OpenCode](https://github.com/anomalyco/opencode), [Hermes](https://github.com/nousresearch/hermes-agent) et [OpenClaw](https://github.com/openclaw/openclaw) ont chacun leur propre philosophie et offrent des capacités différentes. Opter pour l'un plutôt que l'autre peut avoir un impact important sur votre application, et ce choix n'est pas si évident.  
En effet, si nous plaçons exactement le même LLM dans chacun d'eux, nous obtenons quatre agents complètement différents :

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_1.svg)

Pi est l'agent le plus minimaliste, tandis qu'OpenCode utilise un serveur partagé pour gérer différents clients. Hermes réinjecte des *skills* (compétences) dans sa mémoire, alors qu'OpenClaw dispose de plus de 30 canaux de discussion. Et ce ne sont là que quelques-unes des différences…

A partir de leur code source, explorons à travers plus de 30 illustrations, le fonctionnement de ces harnais à partir de zéro. Ce travail se base notamment sur l'harnais pédagogique appelé `TinyAgent`, que Maarten et son co-auteur Jay Alammar ont créé,  pour leur livre *[An Illustrated Guide to AI Agents](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents)*.  
Comme ces *frameworks* évoluent rapidement, ce qui suit se concentre sur une version figée de chacun d'eux. Cela facilitera également la mise à jour de ce guide dans le futur.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_2.svg)

Voici les versions utilisées, si vous souhaitez les examiner vous-même :  
•	[TinyAgent](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents/tree/2fbd07e593) `v0.1.1`  
•	[Pi](https://github.com/earendil-works/pi/tree/381a2d8eb62b9f7e4c710cf66aa516f8a92cb9bd) `v1.2.0`  
•	[OpenCode](https://github.com/anomalyco/opencode/tree/34d8ded0c58dd66808c1d60e081e8c66da12a896) `v2.0.29`  
•	[Hermes](https://github.com/NousResearch/hermes-agent/tree/0e427d788d253630d38a3a51cd76849e73cd6925) `0e427d7`  
•	[OpenClaw](https://github.com/openclaw/openclaw/tree/a05ccb5b279d513b3248955fb79265d2dbd55c70) `v2026.10.3`  
<br><br><br>
  
# <span style="color: #FF0000"> **Qu'est-ce qu'un harnais d'agent ?** </span>  

Pour explorer les harnais d'agents, commençons par le commencement ! À lui seul, un LLM n'est rien de plus qu'une machine qui prend du texte en entrée et produit du texte en sortie. Il lit des *tokens* et génère des *tokens*. Pour en faire quelque chose de plus, nous augmentons le LLM (généralement un [modèle de raisonnement](https://lbourdois.github.io/blog/nlp/LLM_raisonnement/)) avec des capacités supplémentaires comme une **mémoire** et des **outils**, afin qu'il puisse interagir avec son environnement.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_3.svg)

Si le LLM se charge du raisonnement, ces augmentations permettent de le relier au monde extérieur aux *tokens*. Nous obtenons ainsi deux pièces du puzzle :  
•	**Les poids du modèle** : le LLM lui-même  
•	**Le harnais d'agent** : ce qui augmente le LLM et convertit ses *tokens* en actions  

C'est une frontière intéressante à tracer, qui explique clairement la différence entre un LLM et un harnais :

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_4.svg)

Le modèle lui-même est sans état, c'est-à-dire qu'il ne change pas et ne se souvient pas de ce qui s'est passé auparavant. Le **harnais d'agent** correspond à tout ce qui entoure le modèle : il construit les prompts, exécute les outils, stocke les sessions, applique les garde-fous, etc.  
Ensemble, ils forment ce que nous appelons un **[agent](https://lbourdois.github.io/blog/nlp/LLM_Agents/)** !

Ces agents peuvent être très différents les uns des autres. Si nous choisissons un petit LLM, nous pouvons nous attendre à des performances inférieures à celles d'un modèle dit de frontière. Cependant, le harnais a sans doute une influence égale, voire supérieure, sur le résultat. Certains harnais sont petits. D'autres utilisent de nombreux outils. Certains ont moins de garde-fous. D'autres plus de connecteurs. Etc. En regardant à l'intérieur des harnais, on constate de nombreuses différences entre les *frameworks*, en particulier en ce qui concerne leur taille :

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_5.svg)

À gauche, nous commençons avec TinyAgent, un *framework* pédagogique qui montre ce que signifie construire soi-même un harnais. Il est petit car il devait tenir dans le livre ;)  
Les *frameworks* destinés à la production sont nettement plus volumineux, car ils doivent gérer des garde-fous, des états sur plusieurs sessions, des systèmes de mémoire plus complexes, etc. Pi et OpenCode ont une base de code de taille raisonnable, alors qu'OpenClaw est particulièrement imposant. Notez que nous distinguons ici l'application principale des éventuels *plugins*/extensions ajoutables à un *framework*.

Bien qu'il s'agisse dans tous les cas d'agents de code, Hermes et OpenClaw se concentrent davantage sur le cas d'usage « assistant personnel » que les deux autres *frameworks*. Ce n'est pas une mince affaire, ce qui rend leurs bases de code un peu plus volumineuses :

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_6.svg)

Ainsi, les quatre harnais partagent un socle « *Code* » capable de lire, modifier et exécuter du code. Hermes et OpenClaw disposent d'une couche supplémentaire « *Assistant personnel* » qui permet d'utiliser des connecteurs de messagerie (comme Slack), une mémoire personnelle, des réveils programmés, etc.    
Nous allons alors progresser pas à pas, du plus petit (TinyAgent) jusqu'au plus complexe (OpenClaw). Explorons donc chaque *framework*, en commençant par notre petite base de référence, afin de comprendre les composants fondamentaux d'un **harnais d'agent** qui transforme le LLM en agent.  
<br><br><br>
  
# <span style="color: #FF0000">  **TinyAgent** </span>  

Dans le [livre](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents) (dont tout le code est disponible *open-source*), nous créons un `TinyAgent` entièrement à partir de zéro en Python. `TinyAgent` est le harnais qui transforme un modèle Gemma 4 exécuté en local en agent. Contrairement aux quatre autres *frameworks*, il n'est pas destiné à la production mais a un but purement pédagogique. Il ne compte qu'environ 600 lignes de code afin de montrer à quoi ressemble le cœur de la boucle. Sont notamment abordés le raisonnement, la mémoire, les outils, la planification, les sous-agents, et bien plus encore !

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_7.svg)

Il comporte plusieurs petits modules qui relient `TinyAgent` aux différents chapitres, comme `LLM()`, `Memory()`, `Tools()`, etc. Ensemble, ils forment l'agent le plus minimaliste que nous pouvions imaginer, sans serveur, sans connecteurs de messagerie ni quoi que ce soit de sophistiqué ;)

Au sein de cette petite base de code, la boucle principale utilisée s'appelle *Reason and Act* ou [ReAct](https://arxiv.org/abs/2210.03629). Bien qu'il puisse sembler s'agir d'une « vieille » technique (2022 !), c'est la boucle encore utilisée dans tous les *frameworks* abordés dans ce guide. Au lieu de répondre en une seule passe, ReAct demande au modèle de passer par des cycles de raisonnement, d'action et d'observation.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_8.svg)

À chaque itération, le modèle raisonne d'abord sur ce qu'il doit faire ensuite, puis exécute l'action correspondante, et enfin observe la conséquence de cette action. Ce processus se répète jusqu'à ce que le modèle estime avoir rassemblé suffisamment d'informations pour répondre à la question. Les LLM à raisonnement modernes sont spécifiquement entraînés pour ce schéma et utilisent des tokens dédiés pour indiquer quand raisonner, quand appeler un outil et quand s'arrêter.

Visualisons ces étapes en les associant à la boucle principale de TinyAgent. À chaque étape, il va :  
•	**Raisonner** : le modèle réfléchit à la meilleure étape suivante.  
•	**Appeler un outil** : il produit un appel d'outil que le harnais exécute.  
•	**Observer** : il ajoute le résultat de l'appel d'outil à sa mémoire.  

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_9.svg)

Cette boucle principale de `TinyAgent` tient en réalité en moins de [vingt lignes de Python](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents/blob/2fbd07e593/src/illustrated_agents/agent.py#L46-L80) :

```python
def _step(self) -> str | None:
    response = self.llm.generate(
        self.memory.get_messages(), tools=self.tools.schemas
    )
    self.memory.add(
        "assistant", response.content, tool_call=response.tool_call
    )
    if self.tools.is_done(response):
        return response.content

    result = self.tools.execute(response)
    role, observation = self.tools.observation(result)
    self.memory.add(role, observation)
    return None
```

Et c'est largement suffisant pour construire un agent pédagogique fonctionnel !
<br><br><br>
  
# <span style="color: #FF0000">  **Pi** </span>  

[Pi](https://github.com/earendil-works/pi) repose sur la philosophie suivante :

> *« Pi est un harnais d'agent minimal et extensible que vous pouvez vous approprier. »*

C'est le premier harnais destiné à la production de notre comparaison, avec un peu plus de 100 000 lignes de code. Il s'exécute dans votre terminal, sans serveur, avec seulement quatre outils par défaut (`read`, `write`, `edit` et `bash`).

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_10.svg)

Par rapport à `TinyAgent`, il ajoute un meilleur compactage, des outils spécifiques, la possibilité de réorienter en cours d'exécution, et plus encore !   
<br><br>

## <span style="color: #FFBF00"> **Compactage** </span>

Les sessions de programmation finissent par atteindre les limites de la fenêtre de contexte, à mesure que l'agent parcourt de grandes bases de code, effectue des recherches, écrit lui-même du code, etc. Plutôt que de supprimer les anciens échanges, Pi utilise une technique appelée compactage. Celle-ci consiste à réduire une partie de l'historique de la conversation afin de libérer de la place dans la fenêtre de contexte. Dans Pi, lorsque la fenêtre de contexte atteint 184k tokens, l'historique de la conversation est compacté. Lors de ce processus, les échanges les plus anciens sont transmis à un LLM qui en produit un résumé. Les 20k tokens les plus récents, quant à eux, restent strictement identiques afin que le modèle sache précisément ce qu'il était en train de faire.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_11.svg)

Même si nous ajoutions cette fonctionnalité à `TinyAgent`, celui-ci n'enregistre pas sa conversation. Ainsi, lorsque nous fermons le terminal, toute la conversation est perdue. À l'inverse, Pi écrit chaque échange dans un fichier **JSONL**, les échanges étant reliés entre eux par des pointeurs `id` et `parent` :

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_12.svg)

Un énorme avantage de ce système est que vous pouvez facilement revenir à un échange antérieur de la conversation et créer une nouvelle branche. Exactement comme vous le feriez avec git !
<br><br>

## <span style="color: #FFBF00"> **Outils** </span>

Les outils sont sans doute l'un des composants les plus importants d'un agent. Ils concernent généralement la capacité de l'agent à écrire, modifier et créer des fichiers. Dans TinyAgent, nous lui avons donné des outils permettant d'écrire des fichiers entiers. Cependant, lorsque vous ne souhaitez mettre à jour qu'une seule ligne de code, il faut alors réécrire tout le fichier. Pi, lui, dispose d'un outil `edit` qui permet de modifier une ligne bien précise, ce qui réduit considérablement la quantité de texte que le modèle doit écrire.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_13.svg)

Le harnais Pi permet également une meilleure gestion des journaux (*logs*). Si vous lancez par exemple `pytest`, vous risquez d'obtenir un fichier de journal très volumineux (par exemple `pytest.log`). Avec Pi, toutes ces informations sont stockées localement et seules les 2 000 dernières lignes ainsi que le chemin du fichier sont renvoyés au modèle.  
Comme les échecs de tests se trouvent généralement à la fin de la trace, le modèle peut tout de même voir l'erreur et effectuer une recherche dans `pytest.log` si nécessaire via un RAG agentique.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_14.svg)

Ainsi, les outils explicites que le modèle peut utiliser (par exemple `edit`) comme les outils propres au harnais (par exemple la troncature des journaux) sont des composants importants d'un harnais agentique.
<br><br>

## <span style="color: #FFBF00"> **Réorientation** </span>

Enfin, Pi possède une autre capacité intéressante : pouvoir le réorienter (*steering*) **pendant** son exécution !  
Concrètement, pendant que le modèle travaille, vous pouvez lui envoyer une requête pour l'orienter, et il poursuivra son travail. Pour cela, il exécute en parallèle les outils indépendants et, juste avant de renvoyer leurs résultats au LLM, il injecte la requête. Le modèle voit alors le résultat des outils et remarque que l'utilisateur avait quelque chose à ajouter qu'il avait peut-être oublié.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_15.svg)

Nous disposons donc de deux types de messages : un message de **réorientation** (*steer*) qui redirige le prochain appel au LLM, et un message de **suivi** (*follow-up*) qui attend que le modèle ait complètement terminé.  
Dans le moteur de Pi (`[agent-loop.ts#L294-L308](https://github.com/earendil-works/pi/blob/381a2d8eb62b9f7e4c710cf66aa516f8a92cb9bd/packages/agent/src/agent-loop.ts#L294-L308)`), cette distinction ne tient qu'en quelques lignes :

```typescript
while (hasMoreToolCalls || pendingMessages.length > 0) {
  // ... run turn and execute tools ...
  explicitContinuation = decision?.action === "continue";
  pendingMessages = (await config.getSteeringMessages?.()) || [];
  if (hasMoreToolCalls || pendingMessages.length > 0) {
    explicitContinuation = false;
  }
}

// Agent would stop here. Check for follow-up messages.
const followUp = (await config.getFollowUpMessages?.()) || [];
if (followUp.length > 0) {
  explicitContinuation = false;
  pendingMessages = followUp;
  continue;
}
```

`getSteeringMessages()` s'exécute à l'intérieur de la boucle interne active, tandis que `getFollowUpMessages()` attend le moment où l'agent s'arrêterait normalement. Les quatre harnais de production reprennent la compaction, les modifications chirurgicales et la troncature de cette base de référence. Voyons maintenant comment **OpenCode** découple cette boucle du terminal.
<br><br><br>

# <span style="color: #FF0000"> **OpenCode** </span>

La base de code d'[OpenCode](https://github.com/anomalyco/opencode) est à peu près de la même taille que celle de Pi, mais elle ajoute un serveur HTTP devant l'agent, de sorte que différents clients (terminal, application de bureau, etc.) partagent une même session SQLite.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_16.svg)

Par rapport à Pi, OpenCode introduit ce serveur partagé, une base de données SQLite pour suivre les sessions, un mode spécial appelé *Code Mode*, des sous-agents, et plus encore !
<br><br>

## <span style="color: #FFBF00"> **Serveur** </span>

Si nous fermons le terminal de Pi, la boucle s'arrête puisque tout y est exécuté. OpenCode découple ce comportement en écrivant toutes ses traces dans une base de données (par exemple `opencode.db`). Ainsi, si vous fermez le terminal, vous pouvez poursuivre le processus depuis l'application web.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_17.svg)

À chaque étape, le serveur lit l'historique de la session depuis la base de données, effectue une passe du modèle et enregistre les nouvelles informations afin qu'elles puissent être interrogées à l'étape suivante. Cette étape suivante peut être exécutée depuis n'importe où.
<br><br>

## <span style="color: #FFBF00"> **Mode Code** </span>

Lorsqu'un agent est confronté à des cas d'usage complexes, il peut avoir besoin d'exécuter plusieurs outils dans le bon ordre. Avec des harnais plus simples, cela signifie que le LLM exécute un outil par tour et attend le résultat de chaque outil avant d'appeler le suivant. 

OpenCode procède un peu différemment et utilise ce qu'il appelle le **Mode Code**.     
Ce mode permet au LLM d'écrire un court script qui enchaîne ces appels. Au lieu d'exécuter les outils un par un à chaque étape, il les appelle tous d'un coup et ne voit le résultat qu'une fois qu'ils sont tous terminés.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_18.svg)

Ce *Code Mode* est un bon exemple d'une méthodologie appelée [CodeAct](https://arxiv.org/abs/2402.01030). CodeAct est une approche dans laquelle le modèle écrit du code exécutable (par exemple en Python) pour orchestrer sa liste d'appels d'outils. Vu les capacités croissantes de ces modèles, nous pouvons les laisser écrire leurs propres scripts. Ils peuvent ainsi s'en servir non seulement pour orchestrer plusieurs appels d'outils, mais aussi pour en créer de nouveaux !
<br><br>

## <span style="color: #FFBF00"> **Planification** </span>

En parcourant la base de code, nous avons remarqué quelque chose d'intéressant dans la façon dont le mode planification est géré. Nous nous attendions à une architecture de planification spécialisée ou complexe. Au lieu de cela, une méthode plutôt simple mais élégante est utilisée pour basculer entre le mode Construction (*Build Mode*) et le mode Planification (*Plan Mode*).  
Avec cette méthode, la boucle de l'agent reste identique et rien ne change. C'est toujours la même boucle de type ReAct que nous avons vue précédemment. En revanche, lorsque vous passez en **mode Planification**, le harnais bloque l'outil `edit` pour tous les fichiers sauf `plan.md`. Cette limitation pousse le modèle à se concentrer sur la planification. De toute façon, il ne peut rien faire d'autre !  
Lorsque vous passez en **mode Construction**, l'outil `edit` peut de nouveau modifier les fichiers sélectionnés.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_19.svg)

Ces astuces simples illustrent bien la direction que nous prenons. À mesure que les LLM deviennent de plus en plus performants, il devient moins nécessaire de créer des systèmes compliqués.
<br><br>

## <span style="color: #FFBF00"> **Sous-agents** </span>

Le compactage est une excellente technique pour gérer les longues traces qui occupent trop de place dans la fenêtre de contexte du modèle. Ce n'est cependant pas une technique parfaite. Supposons que vous souhaitiez que l'agent explore un nouveau dépôt pour trouver une fonction précise. L'agent peut utiliser des milliers de *tokens* rien que dans ce but. Même si le compactage peut ensuite être appliquée pour réduire l'historique de la conversation, c'est une approche plutôt inefficace. OpenCode dispose d'un moyen plus efficace de compresser l'information : utiliser des sous-agents ! Chaque fois que le modèle doit exécuter des tâches de lecture (`read`, `grep`, `glob`), il demande à un sous-agent de s'en charger. Le sous-agent effectue la tâche, remplit sa propre fenêtre de contexte, mais ne renvoie qu'un résumé de ce qu'il a fait :

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_20.svg)

Une grande fenêtre de contexte est ainsi transformée en un résumé exploitable par l'agent principal. Toutes les recherches effectuées par le sous-agent sont tout simplement jetées.  
C'est un autre bel exemple d'utilisation de techniques simples pour éviter des problèmes plus importants : lancer un sous-agent pour traiter une tâche, puis jeter sa fenêtre de contexte pour éviter que du bruit n'atteigne l'agent principal.
<br><br><br>

# <span style="color: #FF0000"> **Hermes** </span>

Hermes est un *framework* bien plus volumineux, principalement pour une raison : il ajoute une couche **Assistant personnel** qui lui permet d'aller au-delà de la programmation. Il intègre ainsi diverses applications de messagerie (comme Slack et WhatsApp), davantage d'outils (plus de 50) et une grande variété de *skills* (plus de 50) que vous pouvez utiliser.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_21.svg)

Par rapport aux harnais exclusivement orientés code, Hermes ajoute une passerelle multi-messageries, des *skills* auto-apprises, un juge d'approbation, des *workers* parallèles en interne, ainsi que plusieurs environnements d'exécution isolés (*sandbox*) interchangeables.
<br><br>

## <span style="color: #FFBF00"> **Mémoire** </span>

La mémoire d'un harnais principalement dédié au code et celle d'un assistant personnel doivent être un peu différentes. Pour le code, un fichier `AGENTS.md` suffit généralement et permet de faire l'essentiel du chemin. Un harnais destiné à créer un assistant personnel doit aller plus loin et nécessite souvent d'apprendre vos préférences.  
Hermes est un excellent exemple de la manière d'aborder la personnalisation à l'aide de fichiers markdown. Il dispose de fichiers `USER.md` et `MEMORY.md` dans lesquels l'agent peut écrire pour mettre à jour ce qu'il sait de vous et de vos préférences.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_22.svg)

Ces fichiers markdown contiennent différents types d'informations en constante évolution :  
•	`MEMORY.md` : les faits concernant l'environnement, la structure des projets, les particularités des outils et les leçons techniques découvertes par l'agent.  
•	`USER.md` : les faits concernant l'utilisateur, comme son rôle, son style de communication, ses habitudes de travail et ses préférences (par exemple, toujours utiliser pytest).  

Il y a donc une séparation entre l'environnement technique et la structure (`MEMORY.md`) d'une part, et l'utilisateur (`USER.md`) d'autre part. Cette modularité permet au modèle de distinguer facilement les informations relatives au projet des préférences de l'utilisateur.
<br><br>

## <span style="color: #FFBF00"> **Skills** </span>

Hermes intègre plus de 50 *skills* pour des usages variés :  
•	**Productivité** : `obsidian`, `notion`, `google-workspace`, etc.  
•	**Logiciel** : `github-pr-workflow`, `test-driven-development`, `docker-management`, etc.  
•	**Sécurité** : `1password`, `oss-forensics`, etc.  
•	**Agents externes** : `claude-code`, `codex`, etc.  

Ces *skills* sont toutes fournies avec Hermes et lui permettent de réaliser facilement une grande variété de tâches sans que l'utilisateur ait besoin d'installer lui-même de nombreuses *skills* différentes.  
Comme c'est l'usage pour les *skills*, Hermes ne charge que leur en-tête afin de savoir lesquelles sont disponibles. Lorsque l'agent a besoin de lire une *skill* en entier, il peut utiliser l'outil `skill_view("...")` pour la charger de manière sélective.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_23.svg)

Lorsque l'agent commence à travailler, il ne voit que le petit en-tête YAML contenant le nom et la description de chaque *skill*.
<br><br>

## <span style="color: #FFBF00"> **Apprentissage de skills** </span>

Comme nous l'avons vu, Hermes met davantage l'accent sur l'apprentissage des flux de travail (et de l'utilisateur) que les autres harnais.  Bien que`MEMORY.md` et `USER.md` y contribuent, que se passe-t-il si l'agent veut apprendre un schéma précis ? Déverser toutes les informations dans ces fichiers markdown les rendrait assez bruités. À la place, Hermes crée tout simplement de nouvelles *skills* ! 

Il le fait grâce à un **agent relecteur** qui se déclenche à la fin d'une session et détermine s'il faut créer une nouvelle *skill* ou mettre à jour une *skill* existante :

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_24.svg)

L'agent relecteur se déclenche lorsqu'une session a appelé plus de 10 outils. Il examine alors l'ensemble de la trace et se demande si celle-ci peut être condensée en un schéma réutilisable. Par exemple, le modèle aurait pu se contenter de 3 appels d'outils au lieu de plus de 10. Capturer ce schéma rendra les exécutions futures beaucoup plus efficaces. C'est une approche intéressante qui semble combiner les idées de *[Voyager](https://arxiv.org/abs/2305.16291)* pour l'enrichissement progressif d'une bibliothèque de *skills*, et de *[Reflexion](https://arxiv.org/abs/2303.11366)* pour la réflexion sur son propre comportement.
<br><br>

## <span style="color: #FFBF00"> **Sous-agents** </span>

Tout comme OpenCode, Hermes peut lancer des sous-agents pour effectuer une partie de son travail. Mais contrairement à OpenCode, Hermes peut les lancer en parallèle et combine leurs sorties pour produire un ensemble de résumés destinés à l'agent principal :

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_25.svg)

Chaque sous-agent se concentre sur une pièce précise du puzzle (un seul fichier ou un dossier) et renvoie un résumé de ses résultats. Ces résumés sont ensuite transmis à l'agent principal pour qu'il les examine.  
Hermes est un excellent exemple de couche assistant personnel, mais il reste toujours de la place pour davantage de fonctionnalités. Penchons-nous sur le plus gros *framework* : **OpenClaw**.
<br><br><br>

# <span style="color: #FF0000"> **OpenClaw* </span>

**OpenClaw** est l'un des harnais les plus connus et sans conteste le plus gros *framework*. Cela tient en grande partie aux nombreux canaux de discussion, outils et environnements d'exécution dont il dispose pour, en somme, tout faire.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_26.svg)

Ce harnais peut faire tout ce que faisaient les harnais précédents, avec quelques différences et des capacités supplémentaires.
<br><br>

## <span style="color: #FFBF00"> **Passerelle multicanaux** </span>

Hermes dispose déjà d'une passerelle pour acheminer les messages des applications de messagerie vers le LLM. OpenClaw va plus loin avec une passerelle multicanaux qui sépare les conversations personnelles des conversations de groupe, créant ainsi une frontière de confidentialité entre elles.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_27.svg)

Elle est divisée en deux types de sessions : la **session principale** (*Main Session*) et les **sessions de groupe** (*Group Session*). La session principale contient tous vos messages privés, tandis que les sessions de groupe correspondent à des conversations de groupe distinctes, afin de garantir qu'aucune information personnelle n'y fuite.
<br><br>

## <span style="color: #FFBF00"> **Heartbeat** </span>

L'une des choses qui a fait la renommée d'OpenClaw est l'introduction du ***heartbeat*** (battement de cœur). Il s'agit essentiellement d'un déclencheur qui, toutes les 30 minutes, réveille l'agent et lui demande de vérifier s'il y a de nouveaux messages et s'il doit commencer une nouvelle tâche.  
Si l'agent estime qu'il n'y a rien à faire, il reste silencieux. S'il repère par exemple un e-mail important, il peut prévenir l'utilisateur sur l'un des canaux de discussion. Les règles sont consignées dans `HEARTBEAT.md`, afin que l'agent sache à quoi prêter attention toutes les 30 minutes.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_28.svg)

Dans cet exemple, une tâche *cron* démarre chaque matin à 8 h pour créer et envoyer un résumé des nouveaux e-mails. À 8 h 30 (premier *heartbeat*) et à 9 h (deuxième *heartbeat*), l'agent vérifie si une action est nécessaire. Si ce n'est pas le cas, il ne se passe rien. À 9 h 30, un e-mail important arrive et l'agent prévient l'utilisateur.
<br><br>

## <span style="color: #FFBF00"> **Mémoire** </span>

OpenClaw est conçu pour fonctionner en permanence. Or, comme les sessions peuvent durer plusieurs jours, voire plusieurs semaines, le compactage finira par supprimer des informations importantes des traces. Pour l'éviter, OpenClaw exécute ce qu'il appelle un ***memory flush*** juste avant le compactage, ce qui est une façon élégante de dire qu'il écrit la mémoire sur le disque :

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_29.svg)

Pour interroger toutes ces informations au besoin, OpenClaw utilise un RAG agentique. Il s'agit d'une variante hybride du RAG qui s'appuie à la fois sur une technique classique (BM25) et sur une technique plus moderne (les *embeddings*) :

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_30.svg)

Il applique ensuite une décroissance temporelle sur 30 jours afin de réduire la pertinence des fichiers les plus anciens. La *Maximal Marginal Relevance* (MMR) est ensuite utilisée pour dédupliquer et réordonner les résultats. Ces informations réordonnées sont enfin transmises au LLM afin qu'il soit à jour sur les informations importantes.  
Mais ce n'est pas tout !  
Les journaux quotidiens risquent malgré tout d'accumuler des informations bruitées au fil des semaines. Pour éviter cela, OpenClaw effectue une seconde passe appelée ***Scheduled Dreaming*** (rêve programmé) :

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_31.svg)

Chaque nuit, l'agent traverse trois phases de « sommeil » : **léger**, **profond** et **paradoxal** (REM). Il évalue les journaux quotidiens comme nous l'avons vu précédemment (sommeil **léger**), recherche et extrait les faits importants (sommeil **profond**), et enfin les enregistre dans sa mémoire à long terme, à savoir `MEMORY.md` (sommeil **paradoxal**). Puisque l'utilisateur dort de toute façon, pourquoi ne pas en profiter pour consolider ce qui s'est passé dans la journée ?   
<br><br><br>

# <span style="color: #FF0000"> **Comparaison des harnais** </span>

Pour conclure ce guide, nous avons pensé qu'il serait intéressant de mettre ces harnais côte à côte pour voir en quoi ils diffèrent, en commençant par le *prompt* système.  
Avant même que vous ne tapiez le moindre mot, chaque harnais remplit déjà une partie de la fenêtre de contexte avec des instructions système, des fichiers de l'espace de travail et des schémas d'outils.

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_32.svg)

Les cas d'Hermes et d'OpenClaw sont particulièrement intéressants. Ils consomment presque le même nombre de *tokens*, mais pour des raisons très différentes. Hermes mise sur les schémas d'outils (21 outils par défaut), alors qu'OpenClaw n'expose que 7 outils de base par défaut et mise sur les fichiers de l'espace de travail (`SOUL.md`, `MEMORY.md`, règles).

Ensuite, lorsqu'une session approche de la limite de sa fenêtre de contexte, chaque harnais utilise un mécanisme de compactage différent :

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_33.svg)

Hermes compacte relativement tôt par rapport à tous les autres harnais, tandis qu'OpenClaw sauvegarde aussi une grande partie de son contexte dans des journaux quotidiens à des fins de suivi.

Enfin, nous pouvons comparer côte à côte la manière dont les cinq harnais gèrent le stockage des sessions, les fichiers persistants et le rappel d'informations d'une session à l'autre :

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_34.svg)

On voit comment la mémoire évolue à mesure que les harnais deviennent plus complexes. Il est intéressant de constater, par exemple, qu'OpenCode utilise une base de données pour suivre ses sessions, alors qu'OpenClaw enregistre des fichiers quotidiens.  
Cela montre à quel point les harnais peuvent être différents !  
En choisir un n'est d'ailleurs pas si simple. Cela dépend beaucoup de ce que vous recherchez. Voici un aperçu de quelques éléments à prendre en compte :

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_35.svg)
<br><br><br>

# <span style="color: #FF0000"> **Conclusion** </span>

Ceci conclut notre voyage visuel à travers les harnais d'agents *open-source* !   
En espérant que le fait de voir ces *frameworks* côte à côte vous donne une carte mentale claire pour choisir le bon harnais pour votre cas d'usage, voire pour concevoir le vôtre. 

Si vous souhaitez construire ces fondations à partir de zéro, avec l'intégralité du code et des centaines d'illustrations supplémentaires, Jay et Maarten avons passé pas mal de temps à s'assurer qu'il existe une idée directrice unique de ce qu'est un agent dans leur livre *[An Illustrated Guide to AI Agents](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents)*  ([Site officiel](https://ai-agents-book.com/) du livre). En la reliant à tout ce que nous avons abordé ici, nous pouvons dresser une vue d'ensemble de certains principes dans le contexte du harnais :

![](https://raw.githubusercontent.com/lbourdois/blog/refs/heads/master/assets/images/Harnais_agents/image_36.svg)

Le LLM est au centre du harnais, mais le harnais ne le modifie pas. C'est tout ce qui entoure le LLM qui le transforme d'un excellent *chatbot* en quelque chose qui interagit avec le monde.  
<br><br><br>

# <span style="color: #FF0000"> **Références** </span>

- *[A Visual Guide to Agent Harnesses](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-agent-harnesses)* de Maarten GROOTENDORST (2026)
- *[An Illustrated Guide to AI Agents](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents)* de Jay ALAMMAR et Maarten GROOTENDORST (2026)
- *[ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)* de Shunyu YAO, Jeffrey ZHAO, Dian YU, Nan DU, Izhak SHAFRAN, Karthik NARASIMHAN et Yuan CAO (2022)
- *[Executable Code Actions Elicit Better LLM Agents](https://arxiv.org/abs/2402.01030)* de Xingyao WANG, Yangyi CHEN, Lifan YUAN, Yizhe ZHANG, Yunzhu LI, Hao PENG et Heng JI (2024)
- *[Voyager: An Open-Ended Embodied Agent with Large Language Models](https://arxiv.org/abs/2305.16291)* de Guanzhi WANG, Yuqi XIE, Yunfan JIANG, Ajay MANDLEKAR, Chaowei XIAO, Yuke ZHU, Linxi FAN et Anima ANANDKUMAR (2023)
- *[Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366)* de Noah SHINN, Federico CASSANO, Edward BERMAN, Ashwin GOPINATH, Karthik NARASIMHAN et Shunyu YAO (2023)
- [Pi](https://github.com/earendil-works/pi), [OpenCode](https://github.com/anomalyco/opencode), [Hermes](https://github.com/nousresearch/hermes-agent) et [OpenClaw](https://github.com/openclaw/openclaw) (dépôts GitHub)
<br><br><br>

# <span style="color: #FF0000"> **Citation** </span>

```
@inproceedings{Harnais_agents_blog_post,
author = {Loïck BOURDOIS},
title = {Un guide visuel sur les harnais d'agents},
year = {2026},
url = {https://lbourdois.github.io/blog/Harnais_agents/}
}
```

