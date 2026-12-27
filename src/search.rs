use dashmap::DashSet;
use itertools::Itertools;
use rand::prelude::SliceRandom;
use rayon::prelude::*;
use std::{cmp::min, collections::HashSet};

#[derive(Eq, PartialEq, Hash)]
pub struct HashKey<const N: usize>([u32; N]);

struct HyperPlane<const N: usize> {
    coefficients: Vector<N>,
    constant: f32,
}
impl<const N: usize> HyperPlane<N> {
    pub fn point_is_above(&self, point: &Vector<N>) -> bool {
        self.coefficients.dot_product(point) + self.constant >= 0.0
    }
}

#[derive(Copy, Clone)]
pub struct Vector<const N: usize>(pub [f32; N]);
impl<const N: usize> Vector<N> {
    #[inline]
    pub fn subtract_from(&self, vector: &Vector<N>) -> Vector<N> {
        Vector(std::array::from_fn(|i| vector.0[i] - self.0[i]))
    }
    #[inline]
    pub fn avg(&self, vector: &Vector<N>) -> Vector<N> {
        Vector(std::array::from_fn(|i| (self.0[i] + vector.0[i]) * 0.5))
    }
    #[inline]
    pub fn dot_product(&self, vector: &Vector<N>) -> f32 {
        let (a_chunks, a_rem) = self.0.as_chunks::<8>();
        let (b_chunks, b_rem) = vector.0.as_chunks::<8>();

        let mut a_iter = a_chunks.iter();
        let mut b_iter = b_chunks.iter();
        let mut acc = if let (Some(a), Some(b)) = (a_iter.next(), b_iter.next())
        {
            [
                a[0] * b[0],
                a[1] * b[1],
                a[2] * b[2],
                a[3] * b[3],
                a[4] * b[4],
                a[5] * b[5],
                a[6] * b[6],
                a[7] * b[7],
            ]
        } else {
            [0.0f32; 8]
        };

        for (a, b) in a_iter.zip(b_iter) {
            for i in 0..8 {
                acc[i] += a[i] * b[i];
            }
        }

        let s0 = acc[0] + acc[4];
        let s1 = acc[1] + acc[5];
        let s2 = acc[2] + acc[6];
        let s3 = acc[3] + acc[7];
        let mut sum = (s0 + s2) + (s1 + s3);

        for (&a, &b) in a_rem.iter().zip(b_rem.iter()) {
            sum += a * b;
        }
        sum
    }
    #[inline]
    pub fn to_hashkey(&self) -> HashKey<N> {
        // f32 in Rust doesn't implement hash. We use bytes to dedup. While it
        // can't differentiate ~16M ways NaN is written, it's safe for us
        HashKey(std::array::from_fn(|i| self.0[i].to_bits()))
    }
    #[inline]
    pub fn sq_euc_dis(&self, vector: &Vector<N>) -> f32 {
        let (a_chunks, a_rem) = self.0.as_chunks::<8>();
        let (b_chunks, b_rem) = vector.0.as_chunks::<8>();

        let mut a_iter = a_chunks.iter();
        let mut b_iter = b_chunks.iter();
        let mut acc = if let (Some(a), Some(b)) = (a_iter.next(), b_iter.next())
        {
            let d0 = a[0] - b[0];
            let d1 = a[1] - b[1];
            let d2 = a[2] - b[2];
            let d3 = a[3] - b[3];
            let d4 = a[4] - b[4];
            let d5 = a[5] - b[5];
            let d6 = a[6] - b[6];
            let d7 = a[7] - b[7];
            [
                d0 * d0,
                d1 * d1,
                d2 * d2,
                d3 * d3,
                d4 * d4,
                d5 * d5,
                d6 * d6,
                d7 * d7,
            ]
        } else {
            [0.0f32; 8]
        };

        for (a, b) in a_iter.zip(b_iter) {
            for i in 0..8 {
                let d = a[i] - b[i];
                acc[i] += d * d;
            }
        }

        let s0 = acc[0] + acc[4];
        let s1 = acc[1] + acc[5];
        let s2 = acc[2] + acc[6];
        let s3 = acc[3] + acc[7];
        let mut sum = (s0 + s2) + (s1 + s3);

        for (&a, &b) in a_rem.iter().zip(b_rem.iter()) {
            let d = a - b;
            sum += d * d;
        }
        sum
    }
}

enum Node<const N: usize> {
    Inner(Box<InnerNode<N>>),
    Leaf(Box<LeafNode<N>>),
}
struct LeafNode<const N: usize>(Vec<usize>);
struct InnerNode<const N: usize> {
    hyperplane: HyperPlane<N>,
    left_node: Node<N>,
    right_node: Node<N>,
}
pub struct ANNIndex<const N: usize> {
    trees: Vec<Node<N>>,
    ids: Vec<i32>,
    values: Vec<Vector<N>>,
}
impl<const N: usize> ANNIndex<N> {
    fn build_hyperplane(
        indexes: &[usize],
        all_vecs: &[Vector<N>],
    ) -> (HyperPlane<N>, Vec<usize>, Vec<usize>) {
        let mut sample = indexes.choose_multiple(&mut rand::thread_rng(), 2);
        // cartesian eq for hyperplane n * (x - x_0) = 0
        // n (normal vector) is the coefs x_1 to x_n
        let a = *sample.next().unwrap();
        let b = *sample.next().unwrap();
        let coefficients = all_vecs[a].subtract_from(&all_vecs[b]);
        let point_on_plane = all_vecs[a].avg(&all_vecs[b]);
        let constant = -coefficients.dot_product(&point_on_plane);
        let hyperplane = HyperPlane::<N> {
            coefficients,
            constant,
        };
        let half = indexes.len() / 2;
        let (mut above, mut below) =
            (Vec::with_capacity(half), Vec::with_capacity(half));
        for &id in indexes.iter() {
            if hyperplane.point_is_above(&all_vecs[id]) {
                above.push(id)
            } else {
                below.push(id)
            };
        }
        (hyperplane, above, below)
    }

    fn build_a_tree(
        max_size: i32,
        indexes: &[usize],
        all_vecs: &[Vector<N>],
    ) -> Node<N> {
        if indexes.len() <= (max_size as usize) {
            return Node::Leaf(Box::new(LeafNode::<N>(indexes.to_vec())));
        }
        let (plane, above, below) = Self::build_hyperplane(indexes, all_vecs);
        let node_above = Self::build_a_tree(max_size, &above, all_vecs);
        let node_below = Self::build_a_tree(max_size, &below, all_vecs);
        Node::Inner(Box::new(InnerNode::<N> {
            hyperplane: plane,
            left_node: node_below,
            right_node: node_above,
        }))
    }

    fn deduplicate(
        vectors: &[Vector<N>],
        ids: &[i32],
        dedup_vectors: &mut Vec<Vector<N>>,
        ids_of_dedup_vectors: &mut Vec<i32>,
    ) {
        let cap = vectors.len().saturating_sub(1);
        let mut hashes_seen = HashSet::with_capacity(cap);
        dedup_vectors.reserve(cap);
        ids_of_dedup_vectors.reserve(cap);
        for i in 1..vectors.len() {
            let hash_key = vectors[i].to_hashkey();
            if hashes_seen.insert(hash_key) {
                dedup_vectors.push(vectors[i]);
                ids_of_dedup_vectors.push(ids[i]);
            }
        }
    }

    pub fn build_index(
        num_trees: i32,
        max_size: i32,
        vecs: &Vec<Vector<N>>,
        vec_ids: &Vec<i32>,
    ) -> ANNIndex<N> {
        let (mut unique_vecs, mut ids) = (vec![], vec![]);
        Self::deduplicate(vecs, vec_ids, &mut unique_vecs, &mut ids);
        // Trees hold an index into the [unique_vecs] list which is not
        // necessarily its id, if duplicates existed
        let all_indexes: Vec<usize> = (0..unique_vecs.len()).collect();
        let trees: Vec<_> = (0..num_trees)
            .into_par_iter()
            .map(|_| Self::build_a_tree(max_size, &all_indexes, &unique_vecs))
            .collect();
        ANNIndex::<N> {
            trees,
            ids,
            values: unique_vecs,
        }
    }

    fn tree_result(
        query: &Vector<N>,
        n: i32,
        tree: &Node<N>,
        candidates: &DashSet<usize>,
    ) -> i32 {
        // take everything in node, if still needed, take from alternate subtree
        match tree {
            Node::Leaf(box_leaf) => {
                let leaf_values = &(box_leaf.0);
                let num_candidates_found = min(n as usize, leaf_values.len());
                for &val in &leaf_values[..num_candidates_found] {
                    candidates.insert(val);
                }
                num_candidates_found as i32
            }
            Node::Inner(inner) => {
                let above = inner.hyperplane.point_is_above(query);
                let (main, backup) = match above {
                    true => (&(inner.right_node), &(inner.left_node)),
                    false => (&(inner.left_node), &(inner.right_node)),
                };
                match Self::tree_result(query, n, main, candidates) {
                    k if k < n => {
                        k + Self::tree_result(query, n - k, backup, candidates)
                    }
                    k => k,
                }
            }
        }
    }

    pub fn search_approximate(
        &self,
        query: Vector<N>,
        top_k: i32,
    ) -> Vec<(i32, f32)> {
        let candidates = DashSet::new();
        self.trees.par_iter().for_each(|tree| {
            Self::tree_result(&query, top_k, tree, &candidates);
        });
        candidates
            .into_iter()
            .map(|idx| (idx, self.values[idx].sq_euc_dis(&query)))
            .sorted_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .take(top_k as usize)
            .map(|(idx, dis)| (self.ids[idx], dis))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_f32(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let unit = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        unit * 2.0 - 1.0
    }

    fn rand_vec<const N: usize>(state: &mut u64) -> Vector<N> {
        Vector(std::array::from_fn(|_| lcg_f32(state)))
    }

    fn ref_subtract_from<const N: usize>(
        a: &Vector<N>,
        b: &Vector<N>,
    ) -> Vector<N> {
        let coords: [f32; N] =
            a.0.iter()
                .zip(b.0)
                .map(|(x, y)| y - x)
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
        Vector(coords)
    }

    fn ref_avg<const N: usize>(a: &Vector<N>, b: &Vector<N>) -> Vector<N> {
        let coords: [f32; N] =
            a.0.iter()
                .zip(b.0)
                .map(|(x, y)| (x + y) / 2.0)
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
        Vector(coords)
    }

    fn ref_dot_product<const N: usize>(a: &Vector<N>, b: &Vector<N>) -> f32 {
        a.0.iter().zip(b.0).map(|(x, y)| x * y).sum::<f32>()
    }

    fn ref_to_hashkey<const N: usize>(a: &Vector<N>) -> HashKey<N> {
        let data: [u32; N] =
            a.0.iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
        HashKey(data)
    }

    fn ref_sq_euc_dis<const N: usize>(a: &Vector<N>, b: &Vector<N>) -> f32 {
        a.0.iter().zip(b.0).map(|(x, y)| (x - y).powi(2)).sum()
    }

    fn check_vector_ops_parity<const N: usize>(seed: u64, pairs: usize) {
        let mut state = seed;
        for _ in 0..pairs {
            let a = rand_vec::<N>(&mut state);
            let b = rand_vec::<N>(&mut state);

            let sub_got = a.subtract_from(&b);
            let sub_ref = ref_subtract_from(&a, &b);
            for i in 0..N {
                assert_eq!(
                    sub_got.0[i].to_bits(),
                    sub_ref.0[i].to_bits(),
                    "subtract_from mismatch at dim {N} idx {i}"
                );
            }

            let avg_got = a.avg(&b);
            let avg_ref = ref_avg(&a, &b);
            for i in 0..N {
                assert_eq!(
                    avg_got.0[i].to_bits(),
                    avg_ref.0[i].to_bits(),
                    "avg mismatch at dim {N} idx {i}"
                );
            }

            assert!(
                a.to_hashkey() == ref_to_hashkey(&a),
                "to_hashkey mismatch at dim {N}"
            );

            let dot_got = a.dot_product(&b);
            let dot_ref = ref_dot_product(&a, &b);
            let dot_scale: f32 =
                a.0.iter()
                    .zip(b.0.iter())
                    .map(|(x, y)| (x * y).abs())
                    .sum::<f32>()
                    .max(1.0);
            assert!(
                (dot_got - dot_ref).abs() <= 1e-5 * dot_scale,
                "dot_product mismatch at dim {N}: got {dot_got}, ref {dot_ref}"
            );
            assert_eq!(
                dot_got.to_bits(),
                b.dot_product(&a).to_bits(),
                "dot_product not symmetric at dim {N}"
            );

            let sq_got = a.sq_euc_dis(&b);
            let sq_ref = ref_sq_euc_dis(&a, &b);
            let sq_scale = sq_ref.abs().max(1.0);
            assert!(
                (sq_got - sq_ref).abs() <= 1e-5 * sq_scale,
                "sq_euc_dis mismatch at dim {N}: got {sq_got}, ref {sq_ref}"
            );
            assert_eq!(
                sq_got.to_bits(),
                b.sq_euc_dis(&a).to_bits(),
                "sq_euc_dis not symmetric at dim {N}"
            );
            assert_eq!(a.sq_euc_dis(&a), 0.0);
        }
    }

    #[test]
    fn vector_ops_parity_varied_dimensions() {
        check_vector_ops_parity::<0>(0x01, 4);
        check_vector_ops_parity::<1>(0x02, 16);
        check_vector_ops_parity::<3>(0x03, 16);
        check_vector_ops_parity::<7>(0x04, 16);
        check_vector_ops_parity::<8>(0x05, 32);
        check_vector_ops_parity::<15>(0x06, 32);
        check_vector_ops_parity::<32>(0x07, 32);
        check_vector_ops_parity::<128>(0x08, 32);
        check_vector_ops_parity::<300>(0x09, 32);
        check_vector_ops_parity::<768>(0x0a, 16);
    }

    #[test]
    fn lane_and_sign_sensitivity() {
        const N: usize = 35;
        let zero = Vector([0.0f32; N]);
        for k in 0..N {
            let mut a = [0.0f32; N];
            let mut b = [0.0f32; N];
            let val_a = if k % 2 == 0 {
                (k as f32) + 1.5
            } else {
                -((k as f32) + 1.5)
            };
            let val_b = 2.25f32;
            a[k] = val_a;
            b[k] = val_b;
            let va = Vector(a);
            let vb = Vector(b);

            assert_eq!(va.dot_product(&vb), val_a * val_b, "dot lane {k}");
            assert_eq!(
                va.sq_euc_dis(&zero),
                val_a * val_a,
                "sq_euc_dis lane {k}"
            );
            assert_eq!(
                va.subtract_from(&vb).0[k],
                val_b - val_a,
                "subtract_from sign lane {k}"
            );
            assert_eq!(va.avg(&vb).0[k], (val_a + val_b) / 2.0, "avg lane {k}");
            assert_eq!(va.to_hashkey().0[k], val_a.to_bits(), "hash lane {k}");
        }
    }

    #[test]
    fn vector_ops_edge_values() {
        let pos_zero = Vector([0.0f32; 19]);
        let neg_zero = Vector([-0.0f32; 19]);
        assert_eq!(pos_zero.sq_euc_dis(&neg_zero), 0.0);
        assert_eq!(pos_zero.dot_product(&neg_zero), 0.0);
        assert!(pos_zero.to_hashkey() != neg_zero.to_hashkey());

        let small = Vector([1e-18f32; 19]);
        let neg_small = Vector([-1e-18f32; 19]);
        assert_eq!(
            small.sq_euc_dis(&neg_small),
            ref_sq_euc_dis(&small, &neg_small)
        );
        assert_eq!(
            small.dot_product(&neg_small),
            ref_dot_product(&small, &neg_small)
        );

        let large = Vector([1e15f32; 16]);
        let large2 = Vector([-1e15f32; 16]);
        let sq_got = large.sq_euc_dis(&large2);
        let sq_ref = ref_sq_euc_dis(&large, &large2);
        assert!((sq_got - sq_ref).abs() <= 1e-5 * sq_ref);

        let mut with_nan = [1.0f32; 12];
        with_nan[5] = f32::NAN;
        let v_nan = Vector(with_nan);
        let v_one = Vector([1.0f32; 12]);
        assert!(v_nan.sq_euc_dis(&v_one).is_nan());
        assert!(v_nan.dot_product(&v_one).is_nan());

        let mut with_inf = [1.0f32; 12];
        with_inf[9] = f32::INFINITY;
        let v_inf = Vector(with_inf);
        assert!(v_inf.sq_euc_dis(&v_one).is_infinite());
        assert!(v_inf.dot_product(&v_one).is_infinite());

        let hp = HyperPlane {
            coefficients: Vector([1.0, -2.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]),
            constant: -1.0,
        };
        assert!(hp
            .point_is_above(&Vector([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])));
        assert!(!hp
            .point_is_above(&Vector([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])));
    }

    fn verify_ann_accuracy<const N: usize>(seed: u64) {
        let mut state = seed;
        let num_clusters = 8usize;
        let per_cluster = 25usize;
        let mut vecs = Vec::with_capacity(num_clusters * per_cluster + 5);
        let mut ids = Vec::with_capacity(num_clusters * per_cluster + 5);

        // Index 0 is skipped by deduplicate's 1..vectors.len() loop; include a
        // sentinel at 0 so cluster points occupy indices 1..=.
        vecs.push(Vector([999.0f32; N]));
        ids.push(-1);

        let mut next_id = 0i32;
        for c in 0..num_clusters {
            let center: [f32; N] = std::array::from_fn(|j| {
                if (j % num_clusters) == c {
                    10.0
                } else {
                    0.0
                }
            });
            for _ in 0..per_cluster {
                let pt: [f32; N] = std::array::from_fn(|j| {
                    center[j] + 0.05 * lcg_f32(&mut state)
                });
                vecs.push(Vector(pt));
                ids.push(next_id);
                next_id += 1;
            }
        }
        // Append explicit duplicates to verify deduplication keeps unique keys.
        let dup_count = 4usize;
        for k in 1..=dup_count {
            vecs.push(vecs[k]);
            ids.push(10_000 + k as i32);
        }

        let index = ANNIndex::<N>::build_index(12, 10, &vecs, &ids);
        assert_eq!(index.values.len(), num_clusters * per_cluster);
        assert_eq!(index.ids.len(), num_clusters * per_cluster);

        let top_k = 5i32;
        let mut rank1_hits = 0usize;
        let num_queries = 24usize;
        for q_idx in 0..num_queries {
            let corpus_idx = 1 + (q_idx * 7) % (num_clusters * per_cluster);
            let query = vecs[corpus_idx];
            let expected_id = ids[corpus_idx];
            let res = index.search_approximate(query, top_k);

            assert_eq!(res.len(), top_k as usize);
            for w in res.windows(2) {
                assert!(
                    w[0].1 <= w[1].1,
                    "results not sorted by distance at dim {N}"
                );
            }
            for &(id, dist) in &res {
                let pos = ids.iter().position(|&x| x == id).unwrap();
                let ref_dist = ref_sq_euc_dis(&vecs[pos], &query);
                let scale = ref_dist.abs().max(1.0);
                assert!(
                    (dist - ref_dist).abs() <= 1e-5 * scale,
                    "returned distance mismatch at dim {N}: {dist} vs {ref_dist}"
                );
            }
            if res[0].0 == expected_id && res[0].1 == 0.0 {
                rank1_hits += 1;
            }
        }
        assert!(
            rank1_hits >= num_queries - 1,
            "low rank-1 accuracy at dim {N}: {rank1_hits}/{num_queries}"
        );
    }

    #[test]
    fn ann_index_end_to_end_accuracy() {
        verify_ann_accuracy::<8>(0x101);
        verify_ann_accuracy::<32>(0x202);
        verify_ann_accuracy::<128>(0x303);
        verify_ann_accuracy::<300>(0x404);
        verify_ann_accuracy::<768>(0x505);
    }
}
