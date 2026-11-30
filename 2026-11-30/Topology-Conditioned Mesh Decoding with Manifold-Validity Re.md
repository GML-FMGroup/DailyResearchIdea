# Topology-Conditioned Mesh Decoding with Manifold-Validity Regularization for Single-Image Reconstruction

## Motivation

Single-image reconstruction models such as MeshAxiom-Base regress explicit vertex coordinates and triangle lists conditioned only on a face-count budget, so surface validity (manifoldness, watertightness, genus consistency) is enforced only empirically by post-hoc agent repair and never structurally; coordinate-level Chamfer/Hausdorff/edge distances are blind to non-manifold edges and self-intersections, and SPAR3D's point-cloud intermediate inherits the same metric-only supervision. The root cause is that the decoder's output space is unconstrained Euclidean coordinates with no topological state, so the training signal cannot penalize invalid connectivity even when geometric distances are small.

## Key Insight

Manifoldness is a discrete invariant of the edge-incidence graph, not of vertex coordinates, so making per-edge manifold logits and Euler-characteristic budget allocation first-class decoder outputs turns topological validity into a differentiable, face-count-conditioned training objective rather than a post-hoc repair.

## Method

**What it is.** We introduce **TopoMesh**, a face-count-conditioned topology-aware decoder that replaces MeshAxiom-Base's unconstrained coordinate head. Given a single image and a target face budget F, TopoMesh outputs vertex positions V, a triangle list T, and a per-edge manifold/watertightness logit vector m, plus a predicted Euler characteristic χ̂ used to allocate the edge budget.

**Load-bearing assumption (stated explicitly).** The method assumes that a per-edge manifold logit m_e, supervised on the label 1[edge has exactly 2 incident faces] and evaluated over a k-NN candidate graph of regressed vertices, can be trained to predict the manifoldness of the final selected triangle list T. This requires that the incidence structure of the exported mesh be recoverable from local geometric neighborhoods of the coordinate head rather than being determined solely by the discrete triangle-selection procedure. The repair below makes this assumption testable and removes the circularity by computing the supervision target from the selected T itself, not from a k-NN proxy.

**How it works.**

```pseudocode
Input: image I, target face budget F
1. Encode I -> feature map Z (same backbone as MeshAxiom-Base)
2. Budget head: predict genus-consistent edge budget E* = 3F/2 - χ̂/2, with χ̂ regressed from Z (target χ=2 for closed genus-0); also predict a component-count logit c ∈ {1,2,3,4} from Z via a 2-layer MLP (hidden=256, GeLU)
3. Vertex head: regress V in [-1,1]^3 from Z (F*3 vertex slots)
4. Candidate triangle head: for each candidate triangle t in the k-NN graph of V (k=8), predict a score s_t = sigmoid(MLP([z_t, |V_t|, F])) where z_t is the mean of vertex features in t
5. Differentiable top-F selection: select T by straight-through Gumbel-softmax over candidate triangle scores with temperature τ=0.5, constrained to exactly F faces via a greedy top-F assignment; the straight-through estimator passes gradients to s_t
6. Edge head (post-selection): for each edge e in the selected T, compute m_e = sigmoid(MLP([z_e, |V_e|, F])) where z_e is the mean of vertex features of e; the supervision target is 1[edge has exactly 2 incident faces in T]
7. Losses:
   L = L_chamfer + L_hausdorff + L_edge + λ1 * L_manifold + λ2 * L_euler + λ3 * L_lap
   L_manifold = BCE(m_e, 1[edge has exactly 2 incident faces in T])
   L_euler = sum over predicted components c of (χ_c - 2)^2 with χ_c = V_c - E_c + F_c, where components are obtained by connected-component labeling of T
   L_lap = sum over interior vertices ||v - mean(neighbors)||^2 (discrete Laplacian)
   λ1=1.0, λ2=0.5, λ3=0.1
8. Post-hoc projection: for any edge with m_e in [0.3,0.7] and !=2 incident faces, locally re-triangulate its 1-ring to restore 2-incidence before agent export
```

**Why this design.** We chose a per-edge manifold logit over a per-face validity classifier because manifoldness is an edge-incidence property, and per-face scores cannot express the exactly-two-incident-faces condition without an extra aggregation step that loses differentiability; the cost is that the edge head must be evaluated on the selected triangle list rather than a k-NN candidate graph, so some predicted edges are discarded at selection time. We chose a predicted Euler-characteristic budget χ̂ to allocate the edge budget over a fixed 3F/2 edge count because a fixed count cannot represent genus-consistent topology and would force the network to violate χ=V−E+F; the cost is that χ̂ is a coarse global scalar and cannot enforce per-component genus, which is why we add a per-component Euler loss and a component-count head. We chose a discrete Laplacian regularizer over a self-intersection penalty because Laplacian smoothness is differentiable on the vertex set without requiring expensive triangle-triangle intersection tests during training; the cost is that it penalizes legitimate sharp features. Unlike SPAR3D, whose point-cloud intermediate is metric-supervised only, and unlike MeshAxiom-Base, whose coordinate head has no topological state, TopoMesh's edge logits and Euler budget are decoder outputs trained end-to-end, so a domain expert would not describe this as a variant of either: the mechanism change is the addition of a discrete topological state to the output space, not a new loss on the same output.

**Why it measures what we claim.** The per-edge manifold logit m_e measures edge manifoldness because the supervised label 1[edge has exactly 2 incident faces in T] is by definition the manifold condition for an edge in a triangle mesh; this assumption fails when the selected triangle list T omits the true incident face, in which case m_e reflects local graph density rather than global manifoldness. The per-component Euler loss sum_c (χ_c−2)^2 measures genus-consistent watertightness because for a closed orientable surface χ=2−2g, so driving each component's χ_c to 2 is equivalent to genus-0 closedness per component; this assumption fails when the component-count head mispredicts the number of components, in which case the loss can be satisfied by a subset of components. The discrete Laplacian measures local surface regularity because its minimization is equivalent to harmonicity on the 1-ring; this assumption fails at intended sharp edges, in which case it reflects feature suppression rather than validity.

## Contribution

['A face-count-conditioned topology-aware decoder that jointly predicts vertex positions, a triangle list, per-edge manifold logits, and a genus-consistent Euler-characteristic edge budget, making topological validity a differentiable training target rather than a post-hoc repair.', 'A training objective combining per-edge manifold BCE, Euler-characteristic consistency, and discrete Laplacian regularization with Chamfer/Hausdorff/edge distances, and a local 1-ring re-triangulation projection that restores 2-incidence before agent export.', 'An analysis of the trade-off between metric fidelity and topological validity under varying face budgets, identifying where the Euler budget and Laplacian regularizer conflict with sharp-feature preservation.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | MeshAxiom UE asset dev set (500 objects) | Same single-image, face-budgeted regime as target |
| Primary metric | Manifold-edge fraction at fixed face budget | Directly measures the topological state we add |
| Secondary metric | Per-component |χ−2| and component-count accuracy | Tests the per-component Euler repair |
| Baseline | MeshAxiom-Base (unconstrained coordinate head) | Tests whether topology state helps at matched budget |
| Baseline | TRELLIS.2 simplified to 8K faces | Tests against dense-generate-then-simplify pipeline |
| Baseline | SPAR3D (point-intermediate) | Tests point-intermediate vs explicit topology decoder |
| Ablation-of-ours | TopoMesh without edge head and χ̂ (fixed 3F/2) | Isolates contribution of topological outputs |
| Ablation-of-ours | TopoMesh with scalar Euler loss (no per-component) | Isolates per-component Euler repair |

### Why this setup validates the claim

The central claim is that moving a discrete topological state (per-edge manifold logits plus an Euler-characteristic budget) into the decoder output space yields meshes that are more manifold and genus-consistent at a requested face budget than generators that only regress coordinates. The MeshAxiom dev set is the right substrate because it is the one benchmark where a single image and an explicit face count are both inputs, so every method can be compared at matched budget rather than at matched raw output size. MeshAxiom-Base isolates the mechanism change at fixed backbone and training data: if TopoMesh beats it, the gain cannot be attributed to scale or data. TRELLIS.2-simplified tests the competing pipeline of generating dense then simplifying, which is the natural alternative a practitioner would use. SPAR3D tests whether an explicit topology decoder beats a point-cloud intermediate that has no topological state at all. The ablation without edge head and χ̂ is the load-bearing control: it has the same backbone, losses, and face budget but no edge logits and no χ̂, so any gap between it and full TopoMesh is attributable specifically to the added topological state rather than to the Laplacian or Chamfer terms. The second ablation (scalar Euler loss) isolates the per-component repair. Manifold-edge fraction is the correct primary metric because it is exactly the quantity the edge logit is trained to predict, so a null result there would directly contradict the mechanism's stated purpose; a metric like Chamfer alone could improve for unrelated reasons and would not falsify the topological claim. The per-component |χ−2| metric directly tests the repaired Euler loss under multi-component outputs.

### Expected outcome and causal chain

**vs. MeshAxiom-Base** — On a case where the object has thin appendages or occluded concavities (a handled tool, a chair back), MeshAxiom-Base regresses coordinates freely and its output triangle list contains edges with one or three-plus incident faces, because its coordinate head carries no topological state and nothing in its loss penalizes non-manifold incidence. TopoMesh instead predicts a per-edge logit supervised on exactly-two-incidence in the selected T and a per-component Euler budget that forces each χ_c toward 2, so the selection step discards non-manifold candidate edges before export. We expect a clear manifold-edge-fraction gap concentrated on thin-feature and occlusion-heavy objects, with near-parity on compact blob-like objects where free regression rarely violates incidence.

**vs. TRELLIS.2 simplified to 8K faces** — On a case where the dense generator produces a high-resolution mesh with many small disconnected shards or self-intersecting sheets, official simplification to 8K faces collapses and merges triangles without any incidence constraint, leaving non-manifold edges and a per-component χ far from 2 because simplification is geometry-driven, not topology-driven. TopoMesh allocates its edge budget from χ̂ and enforces two-incidence during selection, so it never enters the dense-then-collapse regime. We expect the gap to be largest at tight budgets (2K) and to narrow at 8K, and to be visible as a lower per-component |χ−2| spread across objects rather than a mean shift alone.

**vs. SPAR3D** — On a case where the visible surface is well-observed but the back is ambiguous, SPAR3D's point diffusion produces a plausible point cloud, but the mesh stage has no topological state and the point-cloud intermediate is metric-supervised only, so manifoldness of the final triangle list is unconstrained and genus can drift. TopoMesh's edge logits and per-component Euler loss operate directly on the exported triangle list, so the ambiguity is regularized topologically rather than only geometrically. We expect comparable visible-surface accuracy but a manifold-edge-fraction and watertightness advantage on ambiguous-back objects, with parity on fully-observed objects.

### What would falsify this idea

If TopoMesh's manifold-edge-fraction gain over the ablation is uniform across all object subsets rather than concentrated on thin-feature, occlusion-heavy, and ambiguous-back objects where non-manifold incidence is predicted to arise, then the edge head is not doing topological work and the central claim is wrong. A second falsifier: if the ablation matches full TopoMesh on manifold-edge fraction while per-component χ̂ deviates from 2 on multi-component objects, the per-component Euler budget is not functioning as claimed.

## References

1. MeshAxiom: An Agent-Native 3D Foundation Stack for Programmable Worlds
