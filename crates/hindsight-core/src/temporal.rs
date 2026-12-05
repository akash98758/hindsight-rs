use std::sync::LazyLock;

use chrono::{DateTime, Datelike, Days, Duration, Months, NaiveDate, TimeZone, Utc};
use regex::Regex;

use crate::types::TemporalWindow;

static ISO_DATE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(\d{4})-(\d{2})-(\d{2})\b").unwrap());
static ISO_YEAR_MONTH_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(\d{4})-(\d{2})\b").unwrap());
static RELATIVE_AGO_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b(\d+)\s+(day|days|week|weeks|month|months|year|years)\s+ago\b").unwrap()
});
/// Month names only count as temporal references when a temporal cue precedes them
/// ("in March", "last March", "early May") or an explicit year follows ("March 2026").
/// Without this guard, ordinary words such as "may" (modal verb) or "march" (verb)
/// hijack every query that contains them.
static MONTH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"\b(?:(in|during|since|last|early|late|by)\s+)?(january|february|march|april|may|june|july|august|september|october|november|december)(?:\s+(\d{4}))?\b",
    )
    .unwrap()
});
static QUARTER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bq([1-4])\s+(\d{4})\b").unwrap());
static STANDALONE_YEAR_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b(?:in|during|since)\s+(20\d{2}|19\d{2})\b").unwrap());

/// Extracts a temporal window `[start, end]` from natural language text or queries
/// anchored at `anchor` (typically `Utc::now()` or the memory's `mentioned_at`).
pub fn extract_temporal_window(text: &str, anchor: DateTime<Utc>) -> Option<TemporalWindow> {
    let lower = text.to_ascii_lowercase();

    // 1. Explicit ISO date: YYYY-MM-DD
    if let Some(cap) = ISO_DATE_RE.captures(&lower)
        && let (Ok(y), Ok(m), Ok(d)) = (
            cap[1].parse::<i32>(),
            cap[2].parse::<u32>(),
            cap[3].parse::<u32>(),
        )
        && let Some(date) = NaiveDate::from_ymd_opt(y, m, d)
    {
        return Some(day_window(date, cap[0].to_string()));
    }

    // 2. Explicit YYYY-MM
    if let Some(cap) = ISO_YEAR_MONTH_RE.captures(&lower)
        && let (Ok(y), Ok(m)) = (cap[1].parse::<i32>(), cap[2].parse::<u32>())
        && let Some(start_date) = NaiveDate::from_ymd_opt(y, m, 1)
    {
        return Some(month_window(start_date, cap[0].to_string()));
    }

    // 3. Relative N days/weeks/months/years ago. All arithmetic is checked: a
    // query like "999999999999 days ago" must yield no window, not panic the
    // process (chrono's Sub panics on out-of-range results).
    if let Some(cap) = RELATIVE_AGO_RE.captures(&lower)
        && let Ok(n) = cap[1].parse::<u64>()
    {
        let unit = &cap[2];
        let anchor_naive = anchor.naive_utc();
        // Subtract on NaiveDateTime: `Days`/`checked_sub_days` have no
        // TimeDelta ceiling, so "999999999999 days ago" returns None instead of
        // panicking inside `Duration::seconds`.
        let target = match unit {
            "day" | "days" => anchor_naive.checked_sub_days(Days::new(n)),
            "week" | "weeks" => n
                .checked_mul(7)
                .and_then(|d| anchor_naive.checked_sub_days(Days::new(d))),
            "month" | "months" => u32::try_from(n)
                .ok()
                .and_then(|m| anchor.checked_sub_months(Months::new(m)))
                .map(|dt| dt.naive_utc()),
            "year" | "years" => n
                .checked_mul(12)
                .and_then(|m| u32::try_from(m).ok())
                .and_then(|m| anchor.checked_sub_months(Months::new(m)))
                .map(|dt| dt.naive_utc()),
            _ => Some(anchor_naive),
        };
        let target = Utc.from_utc_datetime(&target?);
        let half_span = match unit {
            "day" | "days" => Duration::hours(12),
            "week" | "weeks" => Duration::days(3),
            "month" | "months" => Duration::days(15),
            _ => Duration::days(180),
        };
        return Some(TemporalWindow {
            start: target.checked_sub_signed(half_span),
            end: target.checked_add_signed(half_span),
            matched_phrase: Some(cap[0].to_string()),
        });
    }

    // 4. Common relative phrases
    let anchor_date = anchor.date_naive();
    if lower.contains("today") {
        return Some(day_window(anchor_date, "today".into()));
    }
    if lower.contains("yesterday") {
        let d = anchor_date - Duration::days(1);
        return Some(day_window(d, "yesterday".into()));
    }
    if lower.contains("last week") {
        let end = Utc.from_utc_datetime(&anchor_date.and_hms_opt(23, 59, 59)?);
        let start = end - Duration::days(7);
        return Some(TemporalWindow {
            start: Some(start),
            end: Some(end),
            matched_phrase: Some("last week".into()),
        });
    }
    if lower.contains("this week") {
        let days_from_mon = anchor_date.weekday().num_days_from_monday() as i64;
        let start_date = anchor_date - Duration::days(days_from_mon);
        let end_date = start_date + Duration::days(6);
        return Some(TemporalWindow {
            start: Some(Utc.from_utc_datetime(&start_date.and_hms_opt(0, 0, 0)?)),
            end: Some(Utc.from_utc_datetime(&end_date.and_hms_opt(23, 59, 59)?)),
            matched_phrase: Some("this week".into()),
        });
    }
    if lower.contains("last month") {
        let first_this_month = NaiveDate::from_ymd_opt(anchor_date.year(), anchor_date.month(), 1)?;
        let prev = first_this_month.checked_sub_months(Months::new(1))?;
        return Some(month_window(prev, "last month".into()));
    }
    if lower.contains("this month") {
        let first_this_month = NaiveDate::from_ymd_opt(anchor_date.year(), anchor_date.month(), 1)?;
        return Some(month_window(first_this_month, "this month".into()));
    }
    if lower.contains("last year") {
        let y = anchor_date.year() - 1;
        return Some(year_window(y, "last year".into()));
    }
    if lower.contains("this year") {
        return Some(year_window(anchor_date.year(), "this year".into()));
    }

    // 5. Named month, only with a temporal cue or an explicit year (see MONTH_RE).
    if let Some(cap) = MONTH_RE.captures(&lower) {
        let has_cue = cap.get(1).is_some();
        let has_year = cap.get(3).is_some();
        let parsed_month = parse_month_name(&cap[2]);
        if (has_cue || has_year)
            && let Some(month) = parsed_month
        {
            let year = if let Some(y_match) = cap.get(3) {
                y_match.as_str().parse::<i32>().ok()?
            } else if cap.get(1).is_some_and(|m| m.as_str() == "last")
                || month > anchor_date.month()
            {
                anchor_date.year() - 1
            } else {
                anchor_date.year()
            };
            if let Some(start_date) = NaiveDate::from_ymd_opt(year, month, 1) {
                return Some(month_window(start_date, cap[0].to_string()));
            }
        }
    }

    // 6. Quarter ("Q1 2026", "Q4 2025")
    if let Some(cap) = QUARTER_RE.captures(&lower)
        && let (Ok(q), Ok(y)) = (cap[1].parse::<u32>(), cap[2].parse::<i32>())
    {
        let start_month = (q - 1) * 3 + 1;
        let start_date = NaiveDate::from_ymd_opt(y, start_month, 1)?;
        let end_date = start_date.checked_add_months(Months::new(3))? - Duration::days(1);
        return Some(TemporalWindow {
            start: Some(Utc.from_utc_datetime(&start_date.and_hms_opt(0, 0, 0)?)),
            end: Some(Utc.from_utc_datetime(&end_date.and_hms_opt(23, 59, 59)?)),
            matched_phrase: Some(cap[0].to_string()),
        });
    }

    // 7. Standalone year ("in 2025"), and "since 2024" as an open-ended
    // window from the start of that year through the anchor.
    if let Some(cap) = STANDALONE_YEAR_RE.captures(&lower)
        && let Ok(y) = cap[1].parse::<i32>()
    {
        if cap[0].trim_start().starts_with("since") {
            let start = NaiveDate::from_ymd_opt(y, 1, 1)?
                .and_hms_opt(0, 0, 0)?
                .and_utc();
            return Some(TemporalWindow {
                start: Some(start),
                end: Some(anchor),
                matched_phrase: Some(cap[0].to_string()),
            });
        }
        return Some(year_window(y, cap[0].to_string()));
    }

    None
}

/// Computes a `[0.0, 1.0]` temporal relevance score for a memory given an optional
/// target window and an anchor timestamp.
pub fn temporal_score(
    occurred_start: Option<DateTime<Utc>>,
    occurred_end: Option<DateTime<Utc>>,
    mentioned_at: DateTime<Utc>,
    window: Option<&TemporalWindow>,
    anchor: DateTime<Utc>,
) -> f32 {
    let mem_start = occurred_start.unwrap_or(mentioned_at);
    let mem_end = occurred_end.unwrap_or(mem_start);

    if let Some(w) = window {
        let w_start = w.start.unwrap_or(DateTime::<Utc>::MIN_UTC);
        let w_end = w.end.unwrap_or(DateTime::<Utc>::MAX_UTC);

        // Direct overlap gets highest score.
        if mem_end >= w_start && mem_start <= w_end {
            return 1.0;
        }

        // Smooth distance decay outside the window (half-life ~ 14 days).
        let gap_days = if mem_end < w_start {
            (w_start - mem_end).num_hours() as f32 / 24.0
        } else {
            (mem_start - w_end).num_hours() as f32 / 24.0
        };
        return (1.0 / (1.0 + gap_days / 14.0)).clamp(0.0, 1.0);
    }

    // Without an explicit temporal filter, apply gentle recency preference
    // (half-life = 60 days).
    let age_days = ((anchor - mem_end).num_hours().max(0) as f32) / 24.0;
    (1.0 / (1.0 + age_days / 60.0)).clamp(0.0, 1.0)
}

fn day_window(date: NaiveDate, phrase: String) -> TemporalWindow {
    let start = date
        .and_hms_opt(0, 0, 0)
        .map(|dt| Utc.from_utc_datetime(&dt));
    let end = date
        .and_hms_opt(23, 59, 59)
        .map(|dt| Utc.from_utc_datetime(&dt));
    TemporalWindow {
        start,
        end,
        matched_phrase: Some(phrase),
    }
}

fn month_window(first_day: NaiveDate, phrase: String) -> TemporalWindow {
    let start = first_day
        .and_hms_opt(0, 0, 0)
        .map(|dt| Utc.from_utc_datetime(&dt));
    let last_day = first_day
        .checked_add_months(Months::new(1))
        .map(|d| d - Duration::days(1))
        .unwrap_or(first_day);
    let end = last_day
        .and_hms_opt(23, 59, 59)
        .map(|dt| Utc.from_utc_datetime(&dt));
    TemporalWindow {
        start,
        end,
        matched_phrase: Some(phrase),
    }
}

fn year_window(year: i32, phrase: String) -> TemporalWindow {
    let start = NaiveDate::from_ymd_opt(year, 1, 1)
        .and_then(|d| d.and_hms_opt(0, 0, 0))
        .map(|dt| Utc.from_utc_datetime(&dt));
    let end = NaiveDate::from_ymd_opt(year, 12, 31)
        .and_then(|d| d.and_hms_opt(23, 59, 59))
        .map(|dt| Utc.from_utc_datetime(&dt));
    TemporalWindow {
        start,
        end,
        matched_phrase: Some(phrase),
    }
}

fn parse_month_name(name: &str) -> Option<u32> {
    match name {
        "january" => Some(1),
        "february" => Some(2),
        "march" => Some(3),
        "april" => Some(4),
        "may" => Some(5),
        "june" => Some(6),
        "july" => Some(7),
        "august" => Some(8),
        "september" => Some(9),
        "october" => Some(10),
        "november" => Some(11),
        "december" => Some(12),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_iso_and_relative_dates() {
        let anchor = Utc.with_ymd_and_hms(2026, 4, 15, 12, 0, 0).unwrap();

        let w1 = extract_temporal_window("What happened on 2026-03-10?", anchor).unwrap();
        assert_eq!(w1.start.unwrap().date_naive().to_string(), "2026-03-10");
        assert_eq!(w1.end.unwrap().date_naive().to_string(), "2026-03-10");

        let w2 = extract_temporal_window("What failed last month in deployment?", anchor).unwrap();
        assert_eq!(w2.start.unwrap().date_naive().to_string(), "2026-03-01");
        assert_eq!(w2.end.unwrap().date_naive().to_string(), "2026-03-31");

        let w3 = extract_temporal_window("bugs fixed yesterday", anchor).unwrap();
        assert_eq!(w3.start.unwrap().date_naive().to_string(), "2026-04-14");
    }

    #[test]
    fn scores_overlap_highest() {
        let anchor = Utc.with_ymd_and_hms(2026, 4, 15, 12, 0, 0).unwrap();
        let w = extract_temporal_window("in March 2026", anchor).unwrap();
        let inside = Utc.with_ymd_and_hms(2026, 3, 15, 10, 0, 0).unwrap();
        let outside = Utc.with_ymd_and_hms(2026, 1, 10, 10, 0, 0).unwrap();

        assert_eq!(
            temporal_score(Some(inside), None, inside, Some(&w), anchor),
            1.0
        );
        assert!(temporal_score(Some(outside), None, outside, Some(&w), anchor) < 0.5);
    }

    #[test]
    fn bare_month_words_do_not_trigger_windows() {
        let anchor = Utc.with_ymd_and_hms(2026, 12, 2, 12, 0, 0).unwrap();

        // "may" as modal verb and "march" as verb must not become month windows.
        assert!(extract_temporal_window("What may cause the outage?", anchor).is_none());
        assert!(extract_temporal_window("How should the team march forward?", anchor).is_none());
        assert!(extract_temporal_window("I may reorganize the storage layout", anchor).is_none());
    }

    #[test]
    fn since_a_year_is_open_ended_through_the_anchor() {
        let anchor = Utc.with_ymd_and_hms(2026, 12, 2, 12, 0, 0).unwrap();
        let w = extract_temporal_window("active since 2024", anchor).unwrap();
        assert_eq!(w.start.unwrap().date_naive().to_string(), "2024-01-01");
        assert_eq!(w.end, Some(anchor));
    }

    #[test]
    fn cued_or_dated_months_still_parse() {
        let anchor = Utc.with_ymd_and_hms(2026, 12, 2, 12, 0, 0).unwrap();

        let w1 = extract_temporal_window("deployments in March 2026", anchor).unwrap();
        assert_eq!(w1.matched_phrase.as_deref(), Some("in march 2026"));
        assert_eq!(w1.start.unwrap().date_naive().to_string(), "2026-03-01");

        // "last March" from December anchors to the previous year's March.
        let w2 = extract_temporal_window("the incident last March", anchor).unwrap();
        assert_eq!(w2.start.unwrap().date_naive().to_string(), "2025-03-01");

        // Explicit year without a cue still counts.
        let w3 = extract_temporal_window("our March 2026 roadmap", anchor).unwrap();
        assert_eq!(w3.start.unwrap().date_naive().to_string(), "2026-03-01");
    }

    #[test]
    fn test_temporal_extraction_variations() {
        let anchor = Utc.with_ymd_and_hms(2026, 4, 15, 12, 0, 0).unwrap();

        // Test quarter extraction
        let q1 = extract_temporal_window("What happened in Q1 2026?", anchor).unwrap();
        assert_eq!(q1.start.unwrap().date_naive().to_string(), "2026-01-01");
        assert_eq!(q1.end.unwrap().date_naive().to_string(), "2026-03-31");

        // Test Q4 extraction
        let q4 = extract_temporal_window("Incidents in Q4 2025", anchor).unwrap();
        assert_eq!(q4.start.unwrap().date_naive().to_string(), "2025-10-01");
        assert_eq!(q4.end.unwrap().date_naive().to_string(), "2025-12-31");

        // Test relative time expressions ("2 weeks ago" -> target = 2026-04-01 +/- 3 days)
        let w7 = extract_temporal_window("Bugs fixed 2 weeks ago", anchor).unwrap();
        let expected_target = Utc.with_ymd_and_hms(2026, 4, 1, 12, 0, 0).unwrap();
        let expected_start = expected_target - chrono::Duration::days(3);
        let expected_end = expected_target + chrono::Duration::days(3);

        assert_eq!(
            w7.start.unwrap().date_naive().to_string(),
            expected_start.date_naive().to_string()
        );
        assert_eq!(
            w7.end.unwrap().date_naive().to_string(),
            expected_end.date_naive().to_string()
        );

        // Test larger relative time expressions ("6 months ago" -> target = 2025-10-15 +/- 15 days)
        let w180 = extract_temporal_window("Issues from 6 months ago", anchor).unwrap();
        assert_eq!(w180.start.unwrap().date_naive().to_string(), "2025-09-30");
        assert_eq!(w180.end.unwrap().date_naive().to_string(), "2025-10-30");

        // Explicit future month+year parses, while unsupported "from now" returns None
        assert!(extract_temporal_window("Plans for 3 months from now", anchor).is_none());
        let w_future = extract_temporal_window("Plans for July 2026", anchor).unwrap();
        assert_eq!(w_future.start.unwrap().year(), 2026);
        assert_eq!(w_future.start.unwrap().month(), 7);
    }

    #[test]
    fn test_temporal_edge_cases() {
        let anchor = Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap();

        // Test very large numbers that might cause overflow:
        // must return None instead of panicking
        assert!(extract_temporal_window("What happened 999999999999 days ago?", anchor).is_none());

        // Test edge of year
        let dec = extract_temporal_window("Deployments in December", anchor).unwrap();
        assert_eq!(dec.start.unwrap().year(), 2025); // Previous year for anchor at Jan 1

        // Test leap years
        let anchor_leap = Utc.with_ymd_and_hms(2024, 3, 1, 0, 0, 0).unwrap();
        let feb_leap =
            extract_temporal_window("Production issues in February", anchor_leap).unwrap();

        // February 2024 has 29 days
        assert_eq!(feb_leap.end.unwrap().day(), 29);
    }

    #[test]
    fn test_complex_overlap_scoring() {
        let anchor = Utc.with_ymd_and_hms(2026, 4, 15, 12, 0, 0).unwrap();
        let window = TemporalWindow {
            start: Some(Utc.with_ymd_and_hms(2026, 4, 1, 0, 0, 0).unwrap()),
            end: Some(Utc.with_ymd_and_hms(2026, 4, 30, 23, 59, 59).unwrap()),
            matched_phrase: Some("April 2026".to_string()),
        };

        // Test exact match
        let exact_time = Utc.with_ymd_and_hms(2026, 4, 15, 12, 0, 0).unwrap();
        let score = temporal_score(Some(exact_time), None, exact_time, Some(&window), anchor);
        assert_eq!(score, 1.0);

        // Test slightly outside window (2 days after window end)
        let just_outside = Utc.with_ymd_and_hms(2026, 5, 2, 23, 59, 59).unwrap();
        let score = temporal_score(
            Some(just_outside),
            None,
            just_outside,
            Some(&window),
            anchor,
        );
        assert!(score < 0.9 && score > 0.5);

        // Test far outside window
        let far_outside = Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap();
        let score = temporal_score(Some(far_outside), None, far_outside, Some(&window), anchor);
        assert!(score < 0.3);

        // Test range that spans the window
        let range_across = (
            Utc.with_ymd_and_hms(2026, 3, 15, 0, 0, 0).unwrap(),
            Utc.with_ymd_and_hms(2026, 5, 15, 0, 0, 0).unwrap(),
        );
        let score = temporal_score(
            Some(range_across.0),
            Some(range_across.1),
            range_across.0,
            Some(&window),
            anchor,
        );
        assert_eq!(score, 1.0);

        // Test events equidistant (7 days) before and after the window
        let before = Utc.with_ymd_and_hms(2026, 3, 25, 0, 0, 0).unwrap();
        let after = Utc.with_ymd_and_hms(2026, 5, 7, 23, 59, 59).unwrap();

        let score_before = temporal_score(Some(before), None, before, Some(&window), anchor);
        let score_after = temporal_score(Some(after), None, after, Some(&window), anchor);

        // Same distance from window, should have similar scores
        assert!((score_before - score_after).abs() < 0.1);
    }
}
