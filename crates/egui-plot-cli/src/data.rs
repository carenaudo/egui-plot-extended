//! Tabular (CSV/TSV/whitespace/stdin) and 2D matrix grid data loaders.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::Path;

/// Loaded delimited text table supporting column lookup by header name or 0-based index.
#[derive(Clone, Debug)]
pub struct TableData {
    /// Column headers (or generated `col0`, `col1`, ... when headerless).
    pub headers: Vec<String>,
    /// Row-major string cells.
    pub rows: Vec<Vec<String>>,
}

/// Loaded dense row-major 2D numeric matrix (`rows x cols`) for heatmap/contour/surface plots.
#[derive(Clone, Debug)]
pub struct MatrixGrid {
    /// Column X coordinates.
    pub x: Vec<f64>,
    /// Row Y coordinates.
    pub y: Vec<f64>,
    /// Row-major grid values (`rows * cols`).
    pub z: Vec<f64>,
    /// Number of columns.
    pub cols: usize,
    /// Number of rows.
    pub rows: usize,
}

impl TableData {
    /// Loads delimited text from `path` or standard input when `path == "-"`.
    pub fn from_path_or_stdin(
        path: &str,
        delimiter: Option<char>,
        has_header: Option<bool>,
    ) -> Result<Self, String> {
        let text = read_source_text(path)?;
        Self::from_str(&text, delimiter, has_header)
    }

    /// Parses delimited text into columns and rows.
    pub fn from_str(
        text: &str,
        delimiter: Option<char>,
        has_header: Option<bool>,
    ) -> Result<Self, String> {
        let raw_lines: Vec<&str> = text
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .collect();
        if raw_lines.is_empty() {
            return Err("input table contains no non-empty data lines".to_owned());
        }

        let delim = delimiter.or_else(|| detect_delimiter(raw_lines[0]));
        let parsed_rows: Vec<Vec<String>> = raw_lines
            .iter()
            .map(|line| split_row(line, delim))
            .filter(|cells| !cells.is_empty())
            .collect();

        let ncols = parsed_rows.iter().map(Vec::len).max().unwrap_or(0);
        if ncols == 0 {
            return Err("input table contains zero columns".to_owned());
        }

        let first_is_header = has_header.unwrap_or_else(|| {
            parsed_rows.len() >= 2 && parsed_rows[0].iter().any(|cell| !is_numeric_cell(cell))
        });

        let (headers, data_rows) = if first_is_header {
            let mut h = parsed_rows[0].clone();
            while h.len() < ncols {
                h.push(format!("col{}", h.len()));
            }
            (h, parsed_rows[1..].to_vec())
        } else {
            let h = (0..ncols).map(|i| format!("col{i}")).collect();
            (h, parsed_rows)
        };

        if data_rows.is_empty() {
            return Err("input table contains headers but no data rows".to_owned());
        }

        Ok(Self {
            headers,
            rows: data_rows,
        })
    }

    /// Number of columns detected in the table.
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.headers.len()
    }

    /// Resolves a column selector by exact header name, trimmed case-insensitive match, or 0-based index.
    pub fn resolve_col(&self, selector: &str) -> Result<usize, String> {
        let sel = selector.trim();
        if let Some(pos) = self.headers.iter().position(|h| h == sel) {
            return Ok(pos);
        }
        if let Some(pos) = self
            .headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case(sel))
        {
            return Ok(pos);
        }
        if let Ok(idx) = sel.parse::<usize>() {
            if idx < self.headers.len() {
                return Ok(idx);
            }
            return Err(format!(
                "column index {idx} out of range (table has {} columns: {:?})",
                self.headers.len(),
                self.headers
            ));
        }
        Err(format!(
            "column {sel:?} not found (available columns: {:?})",
            self.headers
        ))
    }

    /// Parses all cells in column `col_idx` into `f64` (`NaN` for empty / `na` / `nan`).
    pub fn numeric_col(&self, col_idx: usize) -> Result<Vec<f64>, String> {
        let mut out = Vec::with_capacity(self.rows.len());
        for (row_idx, row) in self.rows.iter().enumerate() {
            let raw = row.get(col_idx).map(String::as_str).unwrap_or("");
            out.push(parse_numeric_cell(raw).ok_or_else(|| {
                format!(
                    "non-numeric value {raw:?} in column {} (row {})",
                    self.headers.get(col_idx).map(String::as_str).unwrap_or("?"),
                    row_idx + 1
                )
            })?);
        }
        Ok(out)
    }

    /// Extracts string labels for each row in column `col_idx`.
    #[must_use]
    pub fn string_col(&self, col_idx: usize) -> Vec<String> {
        self.rows
            .iter()
            .map(|r| r.get(col_idx).cloned().unwrap_or_default())
            .collect()
    }

    /// Groups numeric values in `val_col` by ordered unique category keys from `group_col`.
    pub fn grouped_numeric(
        &self,
        group_col: usize,
        val_col: usize,
    ) -> Result<Vec<(String, Vec<f64>)>, String> {
        let vals = self.numeric_col(val_col)?;
        let keys = self.string_col(group_col);
        let mut order = Vec::new();
        let mut map: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for (k, v) in keys.into_iter().zip(vals) {
            if !v.is_finite() {
                continue;
            }
            if !map.contains_key(&k) {
                order.push(k.clone());
            }
            map.entry(k).or_default().push(v);
        }
        Ok(order
            .into_iter()
            .filter_map(|k| map.remove(&k).map(|vs| (k, vs)))
            .collect())
    }
}

impl MatrixGrid {
    /// Loads a numeric 2D matrix from `path` (or `"-"` for stdin), either raw grid or with row/col coordinates.
    pub fn from_path_or_stdin(path: &str, delimiter: Option<char>) -> Result<Self, String> {
        let text = read_source_text(path)?;
        let raw_lines: Vec<&str> = text
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .collect();
        if raw_lines.is_empty() {
            return Err("matrix input contains no non-empty rows".to_owned());
        }
        let delim = delimiter.or_else(|| detect_delimiter(raw_lines[0]));
        let parsed: Vec<Vec<String>> = raw_lines
            .iter()
            .map(|line| split_row(line, delim))
            .filter(|r| !r.is_empty())
            .collect();
        let rows = parsed.len();
        let cols = parsed.first().map_or(0, Vec::len);
        if rows < 2 || cols < 2 {
            return Err(format!("matrix grid must be at least 2x2 (got {rows}x{cols})"));
        }

        // If cell (0,0) is non-numeric text and remaining top-row & left-col cells are numeric,
        // treat row 0[1..] as X coordinates and col 0[1..] as Y coordinates.
        let top_left_non_num = parse_numeric_cell(&parsed[0][0]).is_none();
        if top_left_non_num && rows >= 3 && cols >= 3 {
            let xs: Vec<f64> = parsed[0][1..]
                .iter()
                .map(|c| parse_numeric_cell(c))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| "invalid X coordinate in matrix header row".to_owned())?;
            let mut ys = Vec::with_capacity(rows - 1);
            let mut z = Vec::with_capacity((rows - 1) * (cols - 1));
            for (r_idx, row) in parsed[1..].iter().enumerate() {
                if row.len() != cols {
                    return Err(format!(
                        "jagged matrix row {} (expected {cols} cells, found {})",
                        r_idx + 2,
                        row.len()
                    ));
                }
                let yv = parse_numeric_cell(&row[0])
                    .ok_or_else(|| format!("invalid Y coordinate in matrix row {}", r_idx + 2))?;
                ys.push(yv);
                for cell in &row[1..] {
                    z.push(
                        parse_numeric_cell(cell)
                            .ok_or_else(|| format!("non-numeric matrix cell {cell:?}"))?,
                    );
                }
            }
            return Ok(Self {
                x: xs,
                y: ys,
                z,
                cols: cols - 1,
                rows: rows - 1,
            });
        }

        // Otherwise treat entire grid as values with default 0..cols / 0..rows axes.
        let mut z = Vec::with_capacity(rows * cols);
        for (r_idx, row) in parsed.iter().enumerate() {
            if row.len() != cols {
                return Err(format!(
                    "jagged matrix row {} (expected {cols} cells, found {})",
                    r_idx + 1,
                    row.len()
                ));
            }
            for cell in row {
                z.push(
                    parse_numeric_cell(cell)
                        .ok_or_else(|| format!("non-numeric matrix cell {cell:?}"))?,
                );
            }
        }
        let x = (0..cols).map(|c| c as f64).collect();
        let y = (0..rows).map(|r| r as f64).collect();
        Ok(Self {
            x,
            y,
            z,
            cols,
            rows,
        })
    }
}

pub(crate) fn read_source_text(path: &str) -> Result<String, String> {
    if path == "-" {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("failed reading stdin: {e}"))?;
        Ok(buf)
    } else {
        fs::read_to_string(Path::new(path))
            .map_err(|e| format!("failed reading file {path:?}: {e}"))
    }
}

fn detect_delimiter(line: &str) -> Option<char> {
    [',', '\t', ';']
        .into_iter()
        .find(|&candidate| line.contains(candidate))
}

fn split_row(line: &str, delim: Option<char>) -> Vec<String> {
    match delim {
        Some(d) => line.split(d).map(|s| unquote(s.trim())).collect(),
        None => line
            .split_whitespace()
            .map(|s| unquote(s.trim()))
            .collect(),
    }
}

fn unquote(s: &str) -> String {
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        s[1..s.len() - 1].to_owned()
    } else {
        s.to_owned()
    }
}

fn is_numeric_cell(raw: &str) -> bool {
    parse_numeric_cell(raw).is_some()
}

fn parse_numeric_cell(raw: &str) -> Option<f64> {
    let s = raw.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("nan") || s.eq_ignore_ascii_case("na") {
        return Some(f64::NAN);
    }
    s.parse::<f64>().ok()
}
