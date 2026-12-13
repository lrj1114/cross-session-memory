"""Keep track IDs, semantic IDs, received descriptions and missing responses distinct."""
def summarize_semantic_requests(prompted_track_semantic_map, corrections):
    mapping={int(track):int(semantic) for track,semantic in prompted_track_semantic_map.items()}
    expected=set(mapping.values());received={int(sid) for sid in corrections};valid=set()
    for sid,annotation in corrections.items():
        text=str(getattr(annotation,'semantic_label','') or '').strip()
        if text and text.lower()!='unknown' and not text.startswith('label_'):valid.add(int(sid))
    missing=expected-received;unknown=(expected&received)-valid
    return dict(phase='after runner.run returns; shutdown completed',
        prompted_track_count=len(mapping),prompted_semantic_id_count=len(expected),
        prompted_semantic_ids=sorted(expected),received_prompted_semantic_ids=sorted(expected&received),
        prompted_ids_with_description=sorted(expected&valid),
        prompted_ids_with_empty_unknown_or_placeholder_response=sorted(unknown),
        missing_response_semantic_ids=sorted(missing),
        tracks_without_response=[dict(track_id=track,semantic_id=sid) for track,sid in sorted(mapping.items()) if sid in missing],
        all_prompted_ids_have_response=not missing,
        all_prompted_ids_have_nonplaceholder_description=not (missing|unknown),
        limitations='Prompt map is current orchestrator state, not a complete historical event ledger; received description is not proof it was applied to DSG or semantically correct')
