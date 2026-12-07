# Changelog

## [0.2.0] - Publiée
- Ajout de variantes Unicode optionnelles pour NFC et la segmentation en graphèmes ; les métriques par défaut restent sans normalisation NFC.
- Ajout de diagnostics et d’agrégation des opérations d’édition.
- Ajout de l’évaluation par lots, parallélisable avec la feature optionnelle `parallel`.
- Ajout de la feature optionnelle `serde` pour sérialiser les structures prises en charge.
- Renforcement de la validation des dimensions, scores et pénalités du décodage par faisceau CTC.

## [0.1.0] - En cours de préparation
- Extraction des métriques OCR (`cer`, `wer`, `cer_sans_esp`, `d_mots`, `d_esp`, opérations d'édition) et du décodage CTC générique (`collapse_ctc_ids`, `greedy_decode_ids`, `beam_decode_ids_with_penalties`).
- Intégration de l'identité visuelle (`assets/oel-logo.png`, `BRANDING.md`, `assets/ASSET-LICENSES.md`), de la licence `MIT` (`LICENSE`) et de la politique de sécurité (`SECURITY.md`).
- Archive vérifiée (`oel-ocr-eval-0.1.0.crate`, SHA-256 : `8f6c2a14ae4120f5a00a4e8bec9ad458f473bec2982cf19c6ec5d15f1dfc5bf2`).
