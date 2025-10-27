// Unity WebSocket client using NativeWebSocket (recommended for Editor/IL2CPP/WebGL)
// Install package: Unity Package Manager -> Add package from git URL:
//   https://github.com/endel/NativeWebSocket.git#upm
// Then attach this script to a GameObject and set Host.

using System;
using System.Text;
using System.Threading.Tasks;
using UnityEngine;
using NativeWebSocket;

public class UnityWebSocketClientNative : MonoBehaviour
{
    public string Host = "ws://127.0.0.1:8765";
    public int GridSize = 20;
    public int NumKeys = 4;
    public bool FogOfWar = true;

    private WebSocket _ws;
    private TaskCompletionSource<string> _pendingReply;
    public bool Ready { get; private set; } = false;

    async void Start()
    {
        Application.runInBackground = true;
        await ConnectWithHandshake();
    }

    async Task ConnectWithHandshake()
    {
        _ws = new WebSocket(Host);
        _ws.OnOpen += () => Debug.Log("[WS] Connected (NativeWebSocket)");
        _ws.OnError += (e) => Debug.LogError("[WS] Error: " + e);
        _ws.OnClose += (c) => Debug.Log("[WS] Closed: code=" + c);
        _ws.OnMessage += (bytes) =>
        {
            string msg = Encoding.UTF8.GetString(bytes);
            Debug.Log("[WS] <- " + msg);
            _pendingReply?.TrySetResult(msg);
        };

        await _ws.Connect();
        Debug.Log("[WS] -> hello (sending)");
        await SendHello();
        Debug.Log("[WS] -> reset (sending)");
        await SendRaw("{\"type\":\"reset\"}");
        await ReceiveOnce(); // reset_ack
        Debug.Log("[WS] Handshake complete (NativeWebSocket)");
        Ready = true;
    }

    public async Task SendHello()
    {
        string msg = $"{{\"type\":\"hello\",\"grid_size\":{GridSize},\"num_keys\":{NumKeys},\"fog_of_war\":{(FogOfWar?"true":"false")}}}";
        await SendRaw(msg);
        await ReceiveOnce(); // hello_ack
    }

    public async Task<ActionReply> StepOnce(float[] obs, int t, float reward = 0f, bool done = false)
    {
        // Ensure handshake completed before any step
        int guard = 0;
        while (!Ready && guard < 500)
        {
            await Task.Delay(10);
            guard++;
        }
        if (!Ready)
            throw new Exception("WebSocket client not ready; handshake did not complete");
        string obsJson = SerializeFloatArray(obs);
        string msg = $"{{\"type\":\"observe_step\",\"obs\":{obsJson},\"t\":{t},\"reward\":{reward},\"done\":{(done?"true":"false")}}}";
        await SendRaw(msg);
        string resp = await ReceiveOnce();
        return ParseAction(resp);
    }

    private async Task SendRaw(string json)
    {
        if (_ws == null || _ws.State != WebSocketState.Open)
            throw new Exception("WebSocket not open");
        await _ws.SendText(json);
        Debug.Log("[WS] -> " + json);
    }

    private async Task<string> ReceiveOnce(int timeoutMs = 5000)
    {
        _pendingReply = new TaskCompletionSource<string>();
        var task = _pendingReply.Task;
        var start = Time.realtimeSinceStartup;
        while (true)
        {
#if !UNITY_WEBGL || UNITY_EDITOR
            _ws?.DispatchMessageQueue();
#endif
            if (task.IsCompleted)
                return task.Result;
            if ((Time.realtimeSinceStartup - start) * 1000f > timeoutMs)
                throw new TimeoutException("No reply from server");
            await Task.Delay(10);
        }
    }

    private static string SerializeFloatArray(float[] arr)
    {
        if (arr == null || arr.Length == 0) return "[]";
        var sb = new StringBuilder(arr.Length * 6);
        sb.Append('[');
        for (int i = 0; i < arr.Length; i++)
        {
            if (i > 0) sb.Append(',');
            sb.Append(arr[i].ToString(System.Globalization.CultureInfo.InvariantCulture));
        }
        sb.Append(']');
        return sb.ToString();
    }

    public struct ActionReply
    {
        public int action;
        public string action_name;
        public string objective;
    }

    private static ActionReply ParseAction(string json)
    {
        ActionReply r = new ActionReply { action = 4, action_name = "WAIT", objective = "" };
        try
        {
            int ai = json.IndexOf("\"action\":", StringComparison.Ordinal);
            if (ai >= 0)
            {
                int start = ai + 9;
                int end = json.IndexOfAny(new char[] { ',', '}' }, start);
                if (end > start) int.TryParse(json.Substring(start, end - start).Trim(), out r.action);
            }
            int an = json.IndexOf("\"action_name\":\"", StringComparison.Ordinal);
            if (an >= 0)
            {
                int start = an + 15; int end = json.IndexOf('"', start); if (end > start) r.action_name = json.Substring(start, end - start);
            }
            int obj = json.IndexOf("\"objective\":\"", StringComparison.Ordinal);
            if (obj >= 0)
            {
                int start = obj + 14; int end = json.IndexOf('"', start); if (end > start) r.objective = json.Substring(start, end - start);
            }
        }
        catch { }
        return r;
    }

    void Update()
    {
#if !UNITY_WEBGL || UNITY_EDITOR
        _ws?.DispatchMessageQueue();
#endif
    }

    async void OnApplicationQuit()
    {
        if (_ws != null)
        {
            try { await _ws.Close(); } catch { }
        }
    }
}
