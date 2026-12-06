use std::collections::HashMap;
use unicode_normalization::UnicodeNormalization;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditCounts {
    pub insertions: usize,
    pub deletions: usize,
    pub substitutions: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LineEvaluation {
    pub cer: f64,
    pub wer: f64,
    pub cer_sans_esp: f64,
    pub d_mots: isize,
    pub d_esp: isize,
    pub edit_distance: usize,
    pub edits: EditCounts,
}

pub fn levenshtein<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let n = b.len();
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr: Vec<usize> = vec![0; n + 1];

    for (i, ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    prev[n]
}

pub fn edit_counts<T: PartialEq>(reference: &[T], hypothesis: &[T]) -> EditCounts {
    let m = reference.len();
    let n = hypothesis.len();
    let mut dp = vec![vec![0usize; n + 1]; m + 1];

    for (i, row) in dp.iter_mut().enumerate().take(m + 1) {
        row[0] = i;
    }
    for (j, cell) in dp[0].iter_mut().enumerate().take(n + 1) {
        *cell = j;
    }

    for i in 1..=m {
        for j in 1..=n {
            let sub_cost = usize::from(reference[i - 1] != hypothesis[j - 1]);
            dp[i][j] = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + sub_cost);
        }
    }

    let mut i = m;
    let mut j = n;
    let mut insertions = 0usize;
    let mut deletions = 0usize;
    let mut substitutions = 0usize;

    while i > 0 || j > 0 {
        if i > 0 && j > 0 {
            let sub_cost = usize::from(reference[i - 1] != hypothesis[j - 1]);
            if dp[i][j] == dp[i - 1][j - 1] + sub_cost {
                if sub_cost == 1 {
                    substitutions += 1;
                }
                i -= 1;
                j -= 1;
                continue;
            }
        }
        if i > 0 && dp[i][j] == dp[i - 1][j] + 1 {
            deletions += 1;
            i -= 1;
        } else if j > 0 && dp[i][j] == dp[i][j - 1] + 1 {
            insertions += 1;
            j -= 1;
        } else {
            break;
        }
    }

    EditCounts {
        insertions,
        deletions,
        substitutions,
    }
}

pub fn cer(reference: &str, hypothesis: &str) -> f64 {
    let reference: String = reference.nfc().collect();
    let hypothesis: String = hypothesis.nfc().collect();
    let ref_chars: Vec<char> = reference.chars().collect();
    let hyp_chars: Vec<char> = hypothesis.chars().collect();
    if ref_chars.is_empty() {
        return if hyp_chars.is_empty() { 0.0 } else { 1.0 };
    }
    levenshtein(&ref_chars, &hyp_chars) as f64 / ref_chars.len() as f64
}

pub fn wer(reference: &str, hypothesis: &str) -> f64 {
    let reference: String = reference.nfc().collect();
    let hypothesis: String = hypothesis.nfc().collect();
    let ref_words: Vec<&str> = reference.split_whitespace().collect();
    let hyp_words: Vec<&str> = hypothesis.split_whitespace().collect();
    if ref_words.is_empty() {
        return if hyp_words.is_empty() { 0.0 } else { 1.0 };
    }
    levenshtein(&ref_words, &hyp_words) as f64 / ref_words.len() as f64
}

/// CER calculé après suppression des caractères d'espacement (`char::is_whitespace`).
pub fn cer_sans_esp(reference: &str, hypothesis: &str) -> f64 {
    let ref_nospace: String = reference.chars().filter(|c| !c.is_whitespace()).collect();
    let hyp_nospace: String = hypothesis.chars().filter(|c| !c.is_whitespace()).collect();
    cer(&ref_nospace, &hyp_nospace)
}

/// Delta du nombre de mots : `pred - ref` (négatif = moins de mots prédits).
pub fn d_mots(reference: &str, hypothesis: &str) -> isize {
    let ref_count = reference.split_whitespace().count() as isize;
    let hyp_count = hypothesis.split_whitespace().count() as isize;
    hyp_count - ref_count
}

/// Delta du nombre d'espaces : `pred - ref` (négatif = moins d'espaces prédits).
pub fn d_esp(reference: &str, hypothesis: &str) -> isize {
    let ref_spaces = reference.chars().filter(|c| *c == ' ').count() as isize;
    let hyp_spaces = hypothesis.chars().filter(|c| *c == ' ').count() as isize;
    hyp_spaces - ref_spaces
}

pub fn evaluate_line(reference: &str, hypothesis: &str) -> LineEvaluation {
    let reference: String = reference.nfc().collect();
    let hypothesis: String = hypothesis.nfc().collect();
    let ref_chars: Vec<char> = reference.chars().collect();
    let hyp_chars: Vec<char> = hypothesis.chars().collect();
    LineEvaluation {
        cer: cer(&reference, &hypothesis),
        wer: wer(&reference, &hypothesis),
        cer_sans_esp: cer_sans_esp(&reference, &hypothesis),
        d_mots: d_mots(&reference, &hypothesis),
        d_esp: d_esp(&reference, &hypothesis),
        edit_distance: levenshtein(&ref_chars, &hyp_chars),
        edits: edit_counts(&ref_chars, &hyp_chars),
    }
}

/// Fusionne les identifiants consécutifs identiques puis retire `blank_id`.
pub fn collapse_ctc_ids(frame_ids: &[usize], blank_id: usize) -> Vec<usize> {
    let mut collapsed = Vec::new();
    let mut prev: Option<usize> = None;
    for &id in frame_ids {
        if Some(id) == prev {
            continue;
        }
        prev = Some(id);
        if id != blank_id {
            collapsed.push(id);
        }
    }
    collapsed
}

pub fn greedy_decode_ids<F>(
    frame_ids: &[usize],
    blank_id: usize,
    mut id_to_char: F,
) -> Result<String, String>
where
    F: FnMut(usize) -> Result<char, String>,
{
    let collapsed = collapse_ctc_ids(frame_ids, blank_id);
    let mut out = String::with_capacity(collapsed.len());
    for id in collapsed {
        out.push(id_to_char(id)?);
    }
    Ok(out)
}

#[derive(Clone)]
struct BeamHyp {
    seq: Vec<usize>,
    p_blank: f64,
    p_non_blank: f64,
}

impl BeamHyp {
    fn total_log_prob(&self) -> f64 {
        log_sum_exp(self.p_blank, self.p_non_blank)
    }
}

fn log_sum_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn accumulate_blank(map: &mut HashMap<Vec<usize>, (f64, f64)>, prefix: &[usize], lp: f64) {
    let entry = map
        .entry(prefix.to_vec())
        .or_insert((f64::NEG_INFINITY, f64::NEG_INFINITY));
    entry.0 = log_sum_exp(entry.0, lp);
}

fn accumulate_non_blank(map: &mut HashMap<Vec<usize>, (f64, f64)>, prefix: &[usize], lp: f64) {
    let entry = map
        .entry(prefix.to_vec())
        .or_insert((f64::NEG_INFINITY, f64::NEG_INFINITY));
    entry.1 = log_sum_exp(entry.1, lp);
}

pub fn beam_decode_ids_with_penalties<F>(
    log_probs: &[f64],
    t_steps: usize,
    num_classes: usize,
    beam_width: usize,
    blank_id: usize,
    repeat_penalty: f64,
    spaced_repeat_penalty: f64,
    mut is_space_id: F,
) -> Result<Vec<usize>, String>
where
    F: FnMut(usize) -> bool,
{
    if t_steps == 0 || num_classes == 0 || beam_width == 0 || blank_id >= num_classes {
        return Err("Paramètres invalides pour beam_decode_ids_with_penalties".to_string());
    }
    if log_probs.len() != t_steps * num_classes {
        return Err(format!(
            "Dimension incohérente pour log_probs : attendu {}, reçu {}",
            t_steps * num_classes,
            log_probs.len()
        ));
    }

    let mut beams = vec![BeamHyp {
        seq: Vec::new(),
        p_blank: 0.0,
        p_non_blank: f64::NEG_INFINITY,
    }];

    for t in 0..t_steps {
        let step = &log_probs[t * num_classes..(t + 1) * num_classes];
        let mut next_map: HashMap<Vec<usize>, (f64, f64)> = HashMap::new();

        for hyp in &beams {
            let lp_blank = step[blank_id];
            accumulate_blank(&mut next_map, &hyp.seq, hyp.total_log_prob() + lp_blank);

            for (c, &lp_c) in step.iter().enumerate() {
                if c == blank_id {
                    continue;
                }
                let last = hyp.seq.last().copied();
                if last == Some(c) {
                    accumulate_non_blank(&mut next_map, &hyp.seq, hyp.p_non_blank + lp_c);
                    let mut extended = hyp.seq.clone();
                    extended.push(c);
                    let penalized = hyp.p_blank + lp_c - repeat_penalty.max(0.0);
                    accumulate_non_blank(&mut next_map, &extended, penalized);
                } else {
                    let mut extended = hyp.seq.clone();
                    extended.push(c);
                    let mut penalty = 0.0;
                    if spaced_repeat_penalty > 0.0
                        && hyp.seq.len() >= 2
                        && is_space_id(hyp.seq[hyp.seq.len() - 1])
                        && hyp.seq[hyp.seq.len() - 2] == c
                    {
                        penalty += spaced_repeat_penalty;
                    }
                    let score = hyp.total_log_prob() + lp_c - penalty;
                    accumulate_non_blank(&mut next_map, &extended, score);
                }
            }
        }

        let mut next_beams: Vec<BeamHyp> = next_map
            .into_iter()
            .map(|(seq, (p_blank, p_non_blank))| BeamHyp {
                seq,
                p_blank,
                p_non_blank,
            })
            .collect();

        next_beams.sort_by(|a, b| {
            b.total_log_prob()
                .partial_cmp(&a.total_log_prob())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        next_beams.truncate(beam_width);
        beams = next_beams;
    }

    Ok(beams.into_iter().next().map(|b| b.seq).unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_match_gives_zero_cer_and_wer() {
        assert_eq!(cer("bonjour le monde", "bonjour le monde"), 0.0);
        assert_eq!(wer("bonjour le monde", "bonjour le monde"), 0.0);
        assert_eq!(cer_sans_esp("bonjour le monde", "bonjour le monde"), 0.0);
        assert_eq!(d_mots("bonjour le monde", "bonjour le monde"), 0);
        assert_eq!(d_esp("bonjour le monde", "bonjour le monde"), 0);
    }

    #[test]
    fn insertion_deletion_substitution_and_deltas() {
        let ev = evaluate_line("abc def", "axc def ghi");
        assert_eq!(ev.edits.substitutions, 1);
        assert_eq!(ev.edits.insertions, 4);
        assert_eq!(ev.d_mots, 1);
        assert_eq!(ev.d_esp, 1);

        assert_eq!(d_mots("un deux trois", "un"), -2);
        assert_eq!(d_esp("un deux trois", "undeuxtrois"), -2);
    }

    #[test]
    fn collapse_and_greedy_decode_handle_repeats_and_blanks() {
        assert_eq!(
            collapse_ctc_ids(&[0, 1, 1, 0, 1, 2, 2, 0], 0),
            vec![1, 1, 2]
        );
        let decoded = greedy_decode_ids(&[0, 1, 1, 0, 2, 2, 0], 0, |id| match id {
            1 => Ok('a'),
            2 => Ok('b'),
            _ => Err(format!("id inconnu {id}")),
        })
        .unwrap();
        assert_eq!(decoded, "ab");
    }

    #[test]
    fn empty_hypothesis_gives_full_error() {
        assert_eq!(cer("texte", ""), 1.0);
        assert_eq!(wer("texte cible", ""), 1.0);
        assert_eq!(cer("", ""), 0.0);
        assert_eq!(wer("", ""), 0.0);
    }
}

#[cfg(test)]
mod extended_tests {
    use super::*;

    #[test]
    fn accented_chars_and_spacing_metrics_behave_as_expected() {
        let reference = "élève où ça va";
        let hypothesis = "eleve ou ca va";
        let ev = evaluate_line(reference, hypothesis);

        assert_eq!(ev.d_mots, 0);
        assert_eq!(ev.d_esp, 0);
        assert!(ev.cer > 0.0);
        assert!(ev.cer_sans_esp > 0.0);
        assert!(ev.wer > 0.0);
    }

    #[test]
    fn beam_decode_handles_repeats_blanks_and_invalid_params() {
        // 2 pas de temps, 3 classes (0 = blank, 1 = 'a', 2 = ' ')
        let log_probs = vec![
            -0.1, -2.5, -3.0, // t = 0 -> blank dominant
            -2.5, -0.1, -3.0, // t = 1 -> 'a' dominant
        ];
        let decoded =
            beam_decode_ids_with_penalties(&log_probs, 2, 3, 2, 0, 0.3, 0.4, |id| id == 2).unwrap();
        assert_eq!(decoded, vec![1]);

        let err = beam_decode_ids_with_penalties(&[], 0, 3, 2, 0, 0.3, 0.4, |_| false);
        assert!(err.is_err());

        let err_len = beam_decode_ids_with_penalties(&[-1.0; 5], 2, 3, 2, 0, 0.3, 0.4, |_| false);
        assert!(err_len.is_err());
    }

    #[test]
    fn greedy_decode_reports_unknown_id() {
        let res = greedy_decode_ids(&[0, 99, 0], 0, |id| {
            if id == 1 {
                Ok('a')
            } else {
                Err(format!("id inconnu: {id}"))
            }
        });
        assert!(res.is_err());
    }

    #[test]
    fn empty_reference_with_non_empty_hypothesis_returns_one() {
        assert_eq!(cer("", "abc"), 1.0);
        assert_eq!(wer("", "mot"), 1.0);
        assert_eq!(cer_sans_esp("", "a b"), 1.0);
        assert_eq!(d_mots("", "un deux"), 2);
        assert_eq!(d_esp("", "a b"), 1);
    }
}

#[cfg(test)]
mod debug_protocol_tests {
    use super::*;

    #[test]
    fn reference_lines_exact_match_and_single_edits() {
        let refs = [
            "bonjour tout le monde",
            "élève où ça va",
            "château d été paisible",
            "ligne simple avec espaces",
        ];

        for r in refs {
            let ev = evaluate_line(r, r);
            assert_eq!(ev.cer, 0.0);
            assert_eq!(ev.wer, 0.0);
            assert_eq!(ev.cer_sans_esp, 0.0);
            assert_eq!(ev.d_mots, 0);
            assert_eq!(ev.d_esp, 0);
            assert_eq!(ev.edit_distance, 0);
        }

        // Modification d'un caractère accentué ('é' -> 'e')
        let sub_ev = evaluate_line("élève où ça va", "eleve où ça va");
        assert!(sub_ev.edit_distance >= 1);
        assert!(sub_ev.cer > 0.0);
        assert_eq!(sub_ev.d_mots, 0);

        // Suppression d'un mot complet ("tout ") -> d_mots < 0
        let del_ev = evaluate_line("bonjour tout le monde", "bonjour le monde");
        assert!(del_ev.d_mots < 0);
        assert!(del_ev.d_esp < 0);
        assert!(del_ev.wer > 0.0);

        // Insertion d'un mot ("très ") -> d_mots > 0
        let ins_ev = evaluate_line(
            "ligne simple avec espaces",
            "ligne très simple avec espaces",
        );
        assert!(ins_ev.d_mots > 0);
        assert!(ins_ev.d_esp > 0);
    }
}

#[cfg(test)]
mod unicode_regression_tests {
    use super::*;

    #[test]
    fn cer_treats_canonically_equivalent_unicode_as_equal() {
        assert_eq!(cer("é", "e\u{301}"), 0.0);

        let ev = evaluate_line("é", "e\u{301}");
        assert_eq!(ev.cer, 0.0);
        assert_eq!(ev.edit_distance, 0);
        assert_eq!(
            ev.edits,
            EditCounts {
                insertions: 0,
                deletions: 0,
                substitutions: 0,
            }
        );
    }

    #[test]
    fn wer_treats_canonically_equivalent_unicode_as_equal() {
        assert_eq!(wer("é", "e\u{301}"), 0.0);
    }
}
