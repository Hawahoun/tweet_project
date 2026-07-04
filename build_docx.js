const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell,
  WidthType, ShadingType, AlignmentType, ImageRun, BorderStyle, PageBreak,
  TableOfContents, Header, Footer, PageNumber, ExternalHyperlink, VerticalAlign,
} = require("docx");
const fs = require("fs");
const path = require("path");

const FIG = "reports/figures";
const NAVY = "1A3C6E";
const BLUE = "2C5AA0";
const GREY = "555555";

function h1(text) {
  return new Paragraph({
    text, heading: HeadingLevel.HEADING_1,
    spacing: { before: 360, after: 200 },
  });
}
function h2(text) {
  return new Paragraph({
    text, heading: HeadingLevel.HEADING_2,
    spacing: { before: 280, after: 160 },
  });
}
function h3(text) {
  return new Paragraph({
    text, heading: HeadingLevel.HEADING_3,
    spacing: { before: 200, after: 120 },
  });
}
function p(text, opts = {}) {
  return new Paragraph({
    spacing: { after: 160, line: 276 },
    children: [new TextRun({ text, ...opts })],
  });
}
function pRuns(runs, opts = {}) {
  return new Paragraph({ spacing: { after: 160, line: 276 }, ...opts, children: runs });
}
function bullet(text) {
  return new Paragraph({
    text, bullet: { level: 0 }, spacing: { after: 100 },
  });
}
function boldRun(text) { return new TextRun({ text, bold: true }); }
function normalRun(text) { return new TextRun({ text }); }
function codeRun(text) {
  return new TextRun({ text, font: "Consolas", size: 20, color: "8A2BE2" });
}

const FIG_DIMS = JSON.parse(fs.readFileSync("reports/figures_dims.json", "utf8"));

function imageParagraph(file, widthPx, caption) {
  const filePath = path.join(FIG, file);
  const data = fs.readFileSync(filePath);
  const dims = FIG_DIMS[file];
  const ratio = dims.height / dims.width;
  const width = widthPx;
  const height = Math.round(width * ratio);
  const children = [
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 200, after: caption ? 60 : 200 },
      children: [
        new ImageRun({
          data,
          transformation: { width, height },
          type: path.extname(file).slice(1) === "png" ? "png" : "jpg",
        }),
      ],
    }),
  ];
  if (caption) {
    children.push(
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { after: 220 },
        children: [new TextRun({ text: caption, italics: true, size: 20, color: GREY })],
      })
    );
  }
  return children;
}

function makeCell(text, opts = {}) {
  const { header = false, width, bold = false, align = AlignmentType.CENTER } = opts;
  return new TableCell({
    width: { size: width, type: WidthType.DXA },
    shading: header
      ? { type: ShadingType.CLEAR, fill: NAVY }
      : { type: ShadingType.CLEAR, fill: opts.altFill || "FFFFFF" },
    verticalAlign: VerticalAlign.CENTER,
    margins: { top: 80, bottom: 80, left: 100, right: 100 },
    children: [
      new Paragraph({
        alignment: align,
        children: [
          new TextRun({
            text,
            bold: header || bold,
            color: header ? "FFFFFF" : "222222",
            size: 20,
          }),
        ],
      }),
    ],
  });
}

function comparisonTable() {
  const colWidths = [2200, 1300, 1300, 1300, 1300, 1300, 1900];
  const tableWidth = colWidths.reduce((a, b) => a + b, 0);
  const headers = ["Modèle", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "Temps entraînement"];
  const rows = [
    ["Logistic Regression", "0.976", "0.981", "0.992", "0.986", "0.950", "0.2 s"],
    ["Naive Bayes", "0.843", "0.981", "0.842", "0.906", "0.922", "0.01 s"],
    ["Random Forest", "0.969", "0.969", "0.997", "0.983", "0.923", "5.4 s"],
  ];
  const bestRow = 0; // logistic regression highlighted

  const headerRow = new TableRow({
    tableHeader: true,
    children: headers.map((htext, i) => makeCell(htext, { header: true, width: colWidths[i] })),
  });

  const bodyRows = rows.map((r, ri) =>
    new TableRow({
      children: r.map((cell, ci) =>
        makeCell(cell, {
          width: colWidths[ci],
          bold: ri === bestRow && ci === 4,
          altFill: ri % 2 === 1 ? "F4F6FA" : "FFFFFF",
        })
      ),
    })
  );

  return new Table({
    width: { size: tableWidth, type: WidthType.DXA },
    columnWidths: colWidths,
    rows: [headerRow, ...bodyRows],
  });
}

function criteriaTable() {
  const colWidths = [5600, 2000];
  const tableWidth = colWidths.reduce((a, b) => a + b, 0);
  const data = [
    ["Exploration et prétraitement", "15"],
    ["Utilisation de DVC", "15"],
    ["Représentation des données", "15"],
    ["Construction des modèles", "20"],
    ["Validation et évaluation", "10"],
    ["Optimisation", "10"],
    ["Déploiement", "10"],
    ["Documentation et rapport", "5"],
  ];
  const headerRow = new TableRow({
    tableHeader: true,
    children: [makeCell("Critère", { header: true, width: colWidths[0], align: AlignmentType.LEFT }), makeCell("Points", { header: true, width: colWidths[1] })],
  });
  const bodyRows = data.map(([c, pts], i) =>
    new TableRow({
      children: [
        makeCell(c, { width: colWidths[0], align: AlignmentType.LEFT, altFill: i % 2 === 1 ? "F4F6FA" : "FFFFFF" }),
        makeCell(pts, { width: colWidths[1], altFill: i % 2 === 1 ? "F4F6FA" : "FFFFFF" }),
      ],
    })
  );
  const totalRow = new TableRow({
    children: [
      makeCell("Total", { width: colWidths[0], align: AlignmentType.LEFT, header: true }),
      makeCell("100", { width: colWidths[1], header: true }),
    ],
  });
  return new Table({
    width: { size: tableWidth, type: WidthType.DXA },
    columnWidths: colWidths,
    rows: [headerRow, ...bodyRows, totalRow],
  });
}

const children = [];

// ---------- Title page ----------
children.push(
  new Paragraph({ spacing: { after: 0 }, children: [] }),
  new Paragraph({ spacing: { after: 0 }, children: [] }),
  new Paragraph({ spacing: { after: 0 }, children: [] }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 200 },
    children: [new TextRun({ text: "Détection de Tweets Suspects", bold: true, size: 56, color: NAVY })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 600 },
    children: [new TextRun({ text: "avec Git et DVC", size: 36, color: BLUE })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 100 },
    children: [new TextRun({ text: "Rapport de projet — Examen Final", size: 26, color: GREY, italics: true })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 100 },
    children: [new TextRun({ text: "Ihsaan", size: 24, color: "333333" })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 800 },
    children: [new TextRun({ text: "Juillet 2026", size: 22, color: GREY })],
  }),
  new Paragraph({ children: [new PageBreak()] })
);

// ---------- Introduction ----------
children.push(h1("Introduction"));
children.push(h2("Présentation du problème"));
children.push(p(
  "Les réseaux sociaux, et Twitter en particulier, sont devenus un canal majeur de diffusion d'information mais aussi de contenus suspects, haineux ou trompeurs. Ce projet a pour objectif de construire un système complet de classification automatique capable de distinguer les tweets suspects (label 0) des tweets non suspects (label 1), à partir d'un jeu de données de 60 000 tweets."
));
children.push(p(
  "Au-delà de la performance du modèle, le projet met en pratique l'ensemble du cycle de vie d'un projet de Machine Learning : exploration des données, prétraitement du texte, représentation vectorielle, construction et comparaison de modèles, gestion du déséquilibre des classes, optimisation d'hyperparamètres, et déploiement, le tout avec une gestion rigoureuse des données et du code via Git et DVC (Data Version Control)."
));

// ---------- Méthodologie ----------
children.push(h1("Méthodologie"));

children.push(h2("Exploration des données"));
children.push(p(
  "Le dataset brut contient 60 000 tweets répartis en deux colonnes (message, label), sans valeur manquante. On note 293 doublons (message strictement identique), retirés lors du prétraitement. La caractéristique la plus marquante est le fort déséquilibre des classes : 89,8 % des tweets sont étiquetés « non suspect » (label 1) contre seulement 10,2 % « suspect » (label 0). La longueur des messages varie de 6 à 186 caractères, avec une moyenne de 74 caractères, cohérente avec la nature courte des tweets."
));
children.push(...imageParagraph("class_distribution.png", 420, "Figure 1 — Distribution des classes"));
children.push(...imageParagraph("message_length_distribution.png", 460, "Figure 2 — Distribution de la longueur des tweets par classe"));

children.push(h2("Prétraitement du texte"));
children.push(p(
  "Le nettoyage du texte comprend, dans l'ordre : mise en minuscules, suppression des URLs, suppression des mentions (@utilisateur), suppression du symbole # (le mot du hashtag est conservé), suppression des caractères spéciaux et de la ponctuation, suppression des stop words anglais (le corpus étant très majoritairement anglophone), puis lemmatisation avec WordNet. Les tweets vides après nettoyage sont écartés, ainsi que les doublons, ramenant le dataset à 59 416 lignes exploitables."
));

children.push(h2("Représentation des données"));
children.push(p(
  "L'approche retenue est le TF-IDF (unigrammes + bigrammes, vocabulaire limité à 20 000 termes les plus informatifs). Ce choix est justifié par la nature du corpus : des tweets courts et bruités, pour lesquels TF-IDF offre un excellent compromis entre performance, interprétabilité (poids explicite par terme) et coût de calcul, sans nécessiter de GPU ni de temps d'entraînement long comme des embeddings denses (Word2Vec, BERT), dont le gain se révèle marginal sur ce type de texte très court."
));

children.push(h2("Gestion du déséquilibre des classes"));
children.push(pRuns([
  normalRun("La stratégie retenue est la pondération des classes ("),
  codeRun('class_weight = "balanced"'),
  normalRun(") pour la régression logistique et le Random Forest, et une pondération équivalente par échantillon ("),
  codeRun("sample_weight"),
  normalRun(") pour le Naive Bayes multinomial, qui ne supporte pas nativement "),
  codeRun("class_weight"),
  normalRun(". Cette approche a été préférée à un rééchantillonnage synthétique de type SMOTE, peu adapté à des vecteurs TF-IDF de très haute dimension et parcimonieux."),
]));

children.push(h2("Modèles évalués"));
children.push(p("Trois algorithmes ont été entraînés et comparés :"));
children.push(bullet("Logistic Regression"));
children.push(bullet("Multinomial Naive Bayes"));
children.push(bullet("Random Forest (200 arbres, profondeur max 30)"));
children.push(p(
  "Chaque modèle a été entraîné sur 80 % des données (47 532 tweets) et évalué sur les 20 % restants (11 884 tweets), avec une répartition stratifiée préservant la proportion des classes. Une validation croisée à 5 plis (5-fold cross-validation) sur le F1-score a également été réalisée pour vérifier la stabilité des performances."
));

// ---------- Résultats ----------
children.push(h1("Résultats"));
children.push(h2("Comparaison des modèles"));
children.push(comparisonTable());
children.push(p(""));
children.push(p(
  "La Logistic Regression obtient les meilleures performances globales (F1 = 0.986, ROC-AUC = 0.950), avec une variance très faible en validation croisée (écart-type F1 = 0.0009), signe d'une bonne stabilité. Le Random Forest arrive en deuxième position avec un excellent rappel (0.997) mais un temps d'entraînement nettement plus élevé. Le Naive Bayes, plus simple, souffre d'un rappel plus faible (0.842) sur la classe majoritaire malgré une précision élevée."
));

children.push(h2("Matrice de confusion et courbe ROC (meilleur modèle)"));
children.push(...imageParagraph("confusion_matrix_logistic_regression.png", 380, "Figure 3 — Matrice de confusion, Logistic Regression"));
children.push(...imageParagraph("roc_curve_logistic_regression.png", 380, "Figure 4 — Courbe ROC, Logistic Regression (AUC = 0.950)"));

children.push(h2("Optimisation des hyperparamètres"));
children.push(pRuns([
  normalRun("Une recherche par grille ("),
  codeRun("GridSearchCV"),
  normalRun(", 5 folds, scoring F1) a été menée sur la Logistic Regression, en faisant varier le paramètre de régularisation "),
  codeRun("C"),
  normalRun(" (0.01, 0.1, 1, 10) et le solveur ("),
  codeRun("liblinear"),
  normalRun(", "),
  codeRun("lbfgs"),
  normalRun("). Les paramètres optimaux obtenus sont :"),
]));
children.push(bullet("C = 10"));
children.push(bullet("penalty = l2"));
children.push(bullet("solver = liblinear"));
children.push(bullet("F1 (validation croisée) = 0.985"));
children.push(p(
  "Ce résultat confirme qu'une régularisation faible (C élevé) est préférable ici, le modèle bénéficiant de la richesse du vocabulaire TF-IDF sans sur-apprentissage notable, probablement grâce au volume de données disponible."
));

children.push(h2("Gestion des données et reproductibilité (DVC)"));
children.push(pRuns([
  normalRun("Le projet est versionné avec Git pour le code et DVC pour les données et modèles. Le dataset brut est suivi via "),
  codeRun("data/raw/tweets_suspect.csv.dvc"),
  normalRun(" et poussé vers un stockage distant. Le pipeline complet est défini dans "),
  codeRun("dvc.yaml"),
  normalRun(" en 6 étapes ("),
  codeRun("eda"),
  normalRun(", "),
  codeRun("preprocess"),
  normalRun(", "),
  codeRun("features"),
  normalRun(", "),
  codeRun("train"),
  normalRun(", "),
  codeRun("evaluate"),
  normalRun(", "),
  codeRun("tune"),
  normalRun("), chacune avec ses dépendances, paramètres ("),
  codeRun("params.yaml"),
  normalRun(") et sorties explicites. L'entraînement ("),
  codeRun("train.py"),
  normalRun(") et l'évaluation ("),
  codeRun("evaluate.py"),
  normalRun(") sont volontairement séparés en deux étapes distinctes : la première entraîne les 3 modèles et effectue la validation croisée, la seconde recharge les modèles sauvegardés et calcule les métriques de test, matrices de confusion et courbes ROC. La commande "),
  codeRun("dvc repro"),
  normalRun(" a été exécutée avec succès de bout en bout, garantissant qu'un tiers peut reproduire l'intégralité des résultats via :"),
]));
children.push(new Paragraph({
  spacing: { after: 200 },
  shading: { type: ShadingType.CLEAR, fill: "F0F0F0" },
  children: [new TextRun({ text: "dvc pull", font: "Consolas", size: 20 })],
}));
children.push(new Paragraph({
  spacing: { after: 220 },
  shading: { type: ShadingType.CLEAR, fill: "F0F0F0" },
  children: [new TextRun({ text: "dvc repro", font: "Consolas", size: 20 })],
}));
children.push(...imageParagraph("dvc_pipeline_terminal.png", 560, "Figure 5 — Pipeline DVC (dvc dag) et statut de reproductibilité (dvc status)"));

children.push(h2("Déploiement"));
children.push(p("Deux interfaces de prédiction ont été développées :"));
children.push(bullet("Une application Streamlit (app/streamlit_app.py) permettant de saisir un tweet et d'obtenir instantanément la prédiction ainsi que les probabilités associées à chaque classe."));
children.push(bullet("Une API FastAPI (app/api.py) exposant un endpoint POST /predict acceptant un texte en entrée et renvoyant la classe prédite, le texte nettoyé et les probabilités."));
children.push(p("Les deux interfaces ont été testées avec succès sur des exemples positifs et négatifs, comme illustré ci-dessous."));
children.push(...imageParagraph("streamlit_screenshot_empty.png", 480, "Figure 6 — Interface Streamlit avant saisie"));
children.push(...imageParagraph("streamlit_screenshot_result.png", 420, "Figure 7 — Interface Streamlit après prédiction, avec probabilités"));
children.push(...imageParagraph("api_test_terminal.png", 560, "Figure 8 — Test réel de l'API FastAPI via curl (POST /predict)"));

// ---------- Discussion ----------
children.push(h1("Discussion"));
children.push(h2("Limites du projet"));
children.push(bullet("Le dataset ne fournit pas de définition explicite de ce qui constitue un tweet « suspect » ; l'étiquetage binaire limite l'interprétation fine du phénomène (désinformation, discours haineux, spam, etc. ne sont pas distingués)."));
children.push(bullet("Le fort déséquilibre des classes (90/10), bien que compensé par la pondération des classes, reste un facteur de risque pour la généralisation du modèle sur des tweets suspects rares ou atypiques."));
children.push(bullet("Le prétraitement est calibré pour l'anglais (stop words, lemmatisation WordNet) ; les tweets dans d'autres langues sont traités de façon sous-optimale."));
children.push(bullet("TF-IDF ne capture pas le contexte sémantique ni l'ordre des mots au-delà des bigrammes, contrairement à des approches contextuelles comme BERT."));

children.push(h2("Difficultés rencontrées"));
children.push(p(
  "La principale difficulté a résidé dans le choix d'une stratégie de gestion du déséquilibre adaptée à des vecteurs TF-IDF de haute dimension, où les techniques de sur-échantillonnage synthétique (SMOTE) sont moins pertinentes que sur des données tabulaires denses. La pondération des classes s'est avérée être un compromis efficace et peu coûteux."
));

children.push(h2("Perspectives d'amélioration"));
children.push(bullet("Tester des représentations contextuelles (Sentence Transformers, BERT fine-tuné) pour capter davantage de nuances sémantiques."));
children.push(bullet("Explorer un ré-étiquetage ou un enrichissement du dataset avec des catégories plus fines (désinformation, haine, spam)."));
children.push(bullet("Ajouter un monitoring de dérive du modèle (data drift) en production, couplé à MLflow pour le suivi des expériences en complément de DVC."));
children.push(bullet("Conteneuriser le déploiement (Docker) et automatiser les tests via une intégration continue (CI/CD)."));

// ---------- Conclusion ----------
children.push(h1("Conclusion"));
children.push(p(
  "Ce projet a permis de mettre en œuvre un pipeline complet et reproductible de détection de tweets suspects, depuis l'exploration des données jusqu'au déploiement, avec une gestion rigoureuse via Git et DVC. Le modèle de Logistic Regression sur représentation TF-IDF, optimisé par recherche d'hyperparamètres, atteint un F1-score de 0.986 et un ROC-AUC de 0.950, constituant une base solide pour une mise en production, moyennant les améliorations discutées ci-dessus."
));

// ---------- Annexe : grille d'évaluation ----------
children.push(new Paragraph({ children: [new PageBreak()] }));
children.push(h1("Annexe — Grille d'évaluation du sujet"));
children.push(criteriaTable());

const doc = new Document({
  sections: [
    {
      properties: {
        page: {
          size: { width: 11906, height: 16838 }, // A4
          margin: { top: 1134, bottom: 1134, left: 1134, right: 1134 },
        },
      },
      headers: {
        default: new Header({
          children: [
            new Paragraph({
              alignment: AlignmentType.RIGHT,
              children: [new TextRun({ text: "Détection de Tweets Suspects — Rapport Final", size: 16, color: "999999" })],
            }),
          ],
        }),
      },
      footers: {
        default: new Footer({
          children: [
            new Paragraph({
              alignment: AlignmentType.CENTER,
              children: [
                new TextRun({ text: "Page ", size: 18, color: "999999" }),
                new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "999999" }),
              ],
            }),
          ],
        }),
      },
      children,
    },
  ],
  styles: {
    default: {
      document: { run: { font: "Calibri", size: 22 } },
    },
    paragraphStyles: [
      {
        id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 32, bold: true, color: NAVY, font: "Calibri" },
        paragraph: { spacing: { before: 360, after: 200 }, border: { bottom: { color: NAVY, space: 4, style: BorderStyle.SINGLE, size: 8 } } },
      },
      {
        id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 26, bold: true, color: NAVY, font: "Calibri" },
        paragraph: { spacing: { before: 280, after: 160 } },
      },
      {
        id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 23, bold: true, color: BLUE, font: "Calibri" },
        paragraph: { spacing: { before: 200, after: 120 } },
      },
    ],
  },
});

Packer.toBuffer(doc).then((buffer) => {
  fs.writeFileSync("reports/rapport_detection_tweets_suspects.docx", buffer);
  console.log("docx written");
});
