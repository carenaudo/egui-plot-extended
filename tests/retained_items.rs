//! Retained-item guarantees used by hosts that keep items alive across frames.

use std::sync::Arc;

use egui_plot_ext::data::{GridBuffer, SeriesBuffer};
use egui_plot_ext::items::{Contour, ContourLevels};

#[test]
fn every_buffer_gets_a_distinct_generation() {
    let a = SeriesBuffer::from_vecs(vec![0.0, 1.0], vec![0.0, 1.0]);
    let b = SeriesBuffer::from_vecs(vec![0.0, 1.0], vec![0.0, 1.0]);
    assert_ne!(a.generation(), b.generation(), "equal-shaped data must not share a cache key");

    let mut g = GridBuffer::from_vec(vec![0.0; 4], 2);
    let h = GridBuffer::from_vec(vec![0.0; 4], 2);
    assert_ne!(g.generation(), h.generation());
    let before = g.generation();
    g.update(Arc::from(vec![1.0; 4]), 2);
    assert_ne!(g.generation(), before);
    assert_ne!(g.generation(), h.generation());
}

#[test]
fn clones_share_buffers_and_generation() {
    let a = SeriesBuffer::from_vecs(vec![0.0, 1.0], vec![2.0, 3.0]);
    let b = a.clone();
    assert!(Arc::ptr_eq(a.x_arc(), b.x_arc()));
    assert_eq!(a.generation(), b.generation());
}

#[test]
fn contour_clone_reuses_extracted_lines() {
    let xs: Vec<f64> = (0..16).map(f64::from).collect();
    let z: Vec<f64> = (0..256).map(|i| f64::from((i % 16) * (i / 16))).collect();
    let grid = GridBuffer::from_vec(z, 16);
    let c = Contour::new("c", &xs, &xs, &grid, ContourLevels::Count(6)).id("stable");
    let d = c.clone();
    assert!(!c.polylines().is_empty());
    assert_eq!(c.polylines().as_ptr(), d.polylines().as_ptr());
}
