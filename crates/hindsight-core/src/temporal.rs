use chrono::{DateTime, Datelike, Duration, Months, NaiveDate, TimeZone, Utc};
use regex::Regex;

use crate::types::TemporalWindow;

/// Extracts a temporal window `[start, end]` from natural language text or queries
/// anchored at `anchor` (typically `Utc::now()` or the memory's `mentioned_at`).
pub fn extract_temporal_window(text: &str, anchor: DateTime<Utc>) -> Option<TemporalWindow> {
    let lower = text.to_ascii_lowercase();

    // 1. Explicit ISO date: YYYY-MM-DD
    let iso_re = Regex::new(r"\b(\d{4})-(\d{2})-(\d{2})\b").ok()?;
    if let Some(cap) = iso_re.captures(&lower)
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
    let ym_re = Regex::new(r"\b(\d{4})-(\d{2})\b").ok()?;
    if let Some(cap) = ym_re.captures(&lower)
        && let (Ok(y), Ok(m)) = (cap[1].parse::<i32>(), cap[2].parse::<u32>())
        && let Some(start_date) = NaiveDate::from_ymd_opt(y, m, 1)
    {
        return Some(month_window(start_date, cap[0].to_string()));
    }

    // 3. Relative N days/weeks/months/years ago
    let rel_re =
        Regex::new(r"\b(\d+)\s+(day|days|week|weeks|month|months|year|years)\s+ago\b").ok()?;
    if let Some(cap) = rel_re.captures(&lower)
        && let Ok(n) = cap[1].parse::<i64>()
    {
        let unit = &cap[2];
        let target = match unit {
            "day" | "days" => anchor - Duration::days(n),
            "week" | "weeks" => anchor - Duration::weeks(n),
            "month" | "months" => anchor
                .checked_sub_months(Months::new(n.max(0) as u32))
                .unwrap_or(anchor),
            "year" | "years" => anchor
                .checked_sub_months(Months::new((n.max(0) * 12) as u32))
                .unwrap_or(anchor),
            _ => anchor,
        };
        let half_span = match unit {
            "day" | "days" => Duration::hours(12),
            "week" | "weeks" => Duration::days(3),
            "month" | "months" => Duration::days(15),
            _ => Duration::days(180),
        };
        return Some(TemporalWindow {
            start: Some(target - half_span),
            end: Some(target + half_span),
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

    // 5. Named month optionally with year ("last March", "in March 2025", "March 2026")
    let month_re = Regex::new(
        r"\b(?:(last|in)\s+)?(january|february|march|april|may|june|july|august|september|october|november|december)(?:\s+(\d{4}))?\b",
    )
    .ok()?;
    if let Some(cap) = month_re.captures(&lower) {
        let month = parse_month_name(&cap[2])?;
        let year = if let Some(y_match) = cap.get(3) {
            y_match.as_str().parse::<i32>().ok()?
        } else if cap.get(1).is_some_and(|m| m.as_str() == "last") || month > anchor_date.month() {
            anchor_date.year() - 1
        } else {
            anchor_date.year()
        };
        if let Some(start_date) = NaiveDate::from_ymd_opt(year, month, 1) {
            return Some(month_window(start_date, cap[0].to_string()));
        }
    }

    // 6. Quarter ("Q1 2026", "Q4 2025")
    let q_re = Regex::new(r"\bq([1-4])\s+(\d{4})\b").ok()?;
    if let Some(cap) = q_re.captures(&lower)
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

    // 7. Standalone year ("in 2025")
    let year_re = Regex::new(r"\b(?:in|during|since)\s+(20\d{2}|19\d{2})\b").ok()?;
    if let Some(cap) = year_re.captures(&lower)
        && let Ok(y) = cap[1].parse::<i32>()
    {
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
}
