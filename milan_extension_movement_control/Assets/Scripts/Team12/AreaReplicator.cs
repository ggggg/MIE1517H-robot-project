// Team 12 - duplicates the whole training area (robot + table + agent) so several arms
// collect experience in parallel. Only active while training with mlagents-learn.
using UnityEngine;
using Unity.MLAgents;

public class AreaReplicator : MonoBehaviour
{
    [Tooltip("Total number of arms (including this one) while training")]
    public int copies = 12;
    public float spacing = 2.5f;
    public int columns = 4;

    static bool replicated;

    void Awake()
    {
        if (replicated) return;
        replicated = true;
        var agent = GetComponentInChildren<PickPlaceAgent>();
        if (agent == null || agent.mode != Team12Mode.Train || !Academy.Instance.IsCommunicatorOn) return;

        for (int i = 1; i < copies; i++)
        {
            Vector3 offset = new Vector3((i % columns) * spacing, 0f, (i / columns) * spacing);
            var copy = Instantiate(gameObject, transform.position + offset, transform.rotation);
            copy.name = $"{name} ({i})";
        }
        Debug.Log($"[Team12] Training with {copies} parallel arms");
    }

    void OnDestroy() { replicated = false; }
}
