# `oel-ocr-eval`
![Logo OEL OCR](assets/oel-logo.png)

Crate Rust pure et déterministe dédiée au décodage CTC et aux métriques d’évaluation OCR (`CER`, `WER`, `cer_sans_esp`, deltas `d_mots` / `d_esp` et opérations d’édition). Sans feature activée, elle n’a aucune dépendance externe obligatoire.

## Fonctionnalités optionnelles

- `unicode` : variantes explicites NFC (`cer_nfc`, `wer_nfc`, `evaluate_line_nfc`) et métriques par graphèmes (`cer_graphemes`, `wer_graphemes`), avec variantes NFC (`cer_graphemes_nfc`, `wer_graphemes_nfc`). Les métriques par défaut ne normalisent pas NFC.
- `parallel` : évaluation par lots avec Rayon via `evaluate_lines`; l’ordre des résultats suit celui des entrées.
- `serde` : sérialisation conditionnelle des structures de rapport et d’édition prises en charge.

Le décodeur CTC par faisceau accepte une largeur configurable et calcule les scores en espace logarithmique. Ses scores d’entrée doivent être des log-probabilités ; `-∞` représente une classe impossible. Il rejette `NaN`, `+∞`, les dimensions incohérentes et les paramètres invalides. Les pénalités non finies sont rejetées ; les pénalités négatives sont ramenées à zéro pour les répétitions immédiates et ignorées pour les répétitions séparées par un espace.

Les métriques mesurent les erreurs sur les données fournies : aucune amélioration de précision n’est garantie sans évaluation expérimentale sur un corpus représentatif, notamment pour le vietnamien.

- **Marque et identité visuelle :** voir [`BRANDING.md`](BRANDING.md) et [`assets/ASSET-LICENSES.md`](assets/ASSET-LICENSES.md) (droits réservés à `hzlmaminirinarh@duck.com`).
- **Sécurité :** voir [`SECURITY.md`](SECURITY.md).
- **Évolutivité IA :** les composants adaptatifs ou d’apprentissage sont isolés dans des crates dédiées afin de préserver un socle déterministe et reproductible.
