"""MSVTNet's published auxiliary-branch classification loss, shared across methods.

Other backbones retain exactly their original single-head cross-entropy path.
Domain alignment is still computed from the final CLS representation only.
"""
def forward_supervised(model, x):
    if getattr(model, 'uses_auxiliary_loss', False):
        return model.forward_features_with_aux(x)
    features=model.forward_features(x)
    return features,model.classify_features(features),[]

def classification_loss(logits, branches, y, criterion):
    loss=criterion(logits,y)
    if not branches:
        return loss
    if len(branches)!=4:
        raise ValueError('Registered MSVTNet must have exactly four auxiliary branches')
    # The author implementation SUMS, not averages, the four branch losses.
    return 0.6*loss + 0.4*sum(criterion(branch,y) for branch in branches)

def loss_metadata(backbone):
    return dict(
        classification_objective=('0.6 * CE_final + 0.4 * SUM_4(CE_branch)' if backbone=='msvtnet' else 'CE_final'),
        auxiliary_heads_used_for_inference=False,
        validation_metric='target MI final-head cross-entropy; auxiliary losses excluded',
    )
