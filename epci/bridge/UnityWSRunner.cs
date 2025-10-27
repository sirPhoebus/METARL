// Runner that ties UnityWebSocketClientNative + UnityGridAdapter.
// Drop this on a GameObject with both components attached.

using System.Threading.Tasks;
using UnityEngine;

[RequireComponent(typeof(UnityWebSocketClientNative))]
[RequireComponent(typeof(UnityGridAdapter))]
public class UnityWSRunner : MonoBehaviour
{
    public float StepHz = 5f;
    private UnityWebSocketClientNative _client;
    private UnityGridAdapter _adapter;
    private int _t;

    async void Start()
    {
        Application.runInBackground = true;
        _client = GetComponent<UnityWebSocketClientNative>();
        _adapter = GetComponent<UnityGridAdapter>();
        // Wait until client has completed handshake
        int guard = 0;
        while (!_client.Ready && guard < 300)
        {
            await Task.Delay(50);
            guard++;
        }
        _ = Loop();
    }

    private async Task Loop()
    {
        int delayMs = Mathf.Max(10, Mathf.RoundToInt(1000f / Mathf.Max(0.1f, StepHz)));
        while (true)
        {
            var obs = _adapter.BuildObservationFlat();
            var reply = await _client.StepOnce(obs, _t, 0f, false);
            var outcome = _adapter.ApplyAction(reply.action);
            _t++;
            await Task.Delay(delayMs);
            if (outcome.done)
            {
                Debug.Log($"[RUNNER] Episode done: {outcome.reason}, reward={outcome.reward}");
                _t = 0; // new episode; keep layout as-is or reset externally
            }
        }
    }
}
