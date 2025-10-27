Here’s a clean, step-by-step to get the Unity side running and talking to the Python server.
                                                                                                                                                                                               
  Prereqs                                                                                                                                                                                      
                                                                                                                                                                                               
  - Python server running:                                                                                                                                                                     
      - pip install websockets                                                                                                                                                                 
      - From repo root: python -m bridge.ws_server                                                                                                                                             
      - You should see: [ws] Listening on ws://0.0.0.0:8765                                                                                                                                    
                                                                                                                                                                                               
  Unity setup (one-time)                                                                                                                                                                       
                                                                                                                                                                                               
  - Create a 2D project (any recent Unity works).
  - Player Settings → Other Settings:                                                                                                                                                          
      - Api Compatibility Level: .NET 4.x (needed for ClientWebSocket).                                                                                                                        
      - Run In Background: enabled (recommended for testing).                                                                                                                                  
  - In your Unity project, copy these two scripts from the repo into Assets:                                                                                                                   
      - bridge/UnityWebSocketClient.cs                                                                                                                                                         
      - bridge/UnityGridDriver.cs                                                                                                                                                              
                                                                                                                                                                                               
  Scene wiring (2 minutes)                                                                                                                                                                     
                                                                                                                                                                                               
  - Create an empty GameObject named Bridge.                                                                                                                                                   
  - Add Component → UnityWebSocketClient.                                                                                                                                                      
      - Host: ws://127.0.0.1:8765                                                                                                                                                              
      - GridSize: 10 (or your choice)                                                                                                                                                          
      - NumKeys: 2                                                                                                                                                                             
      - FogOfWar: checked or unchecked (your choice)                                                                                                                                           
  - Add Component → UnityGridDriver.                                                                                                                                                           
      - N: same as GridSize                                                                                                                                                                    
      - K: same as NumKeys                                                                                                                                                                     
      - FogOfWar and VisionRadius: match what you want to test                                                                                                                                 
      - StepHz: 5                                                                                                                                                                              
      - CellSize: 0.5 (for gizmo drawing)                                                                                                                                                      
      - Seed: any integer                                                                                                                                                                      
                                                                                                                                                                                               
  Press Play                                                                                                                                                                                   
                                                                                                                                                                                               
  - The client connects (hello + reset) and starts sending observations 5 times per second.                                                                                                    
  - The Python server returns actions; the driver applies them.                                                                                                                                
  - In the Scene view you’ll see simple gizmos:                                                                                                                                                
      - Cyan square = agent                                                                                                                                                                    
      - Green square = door                                                                                                                                                                    
  - The agent will fetch keys and then open the door (episode restarts on success).

  What’s happening under the hood

  - UnityGridDriver simulates a tiny tile world (no walls/hazards/blocks in this minimal demo), builds the flat observation vector exactly as in the protocol, and calls StepOnce(obs, t).     
  - The Python server keeps a belief map, plans a safe next step, and replies with an action index (0..5).
  - Driver applies the action and re-sends the next observation.

  Common checks

  - If there’s no movement:
      - Confirm the server is running and UnityWebSocketClient Host matches (127.0.0.1:8765).
      - Check Unity Console for [WS] logs. If you don’t see hello_ack/reset_ack, the socket didn’t connect.
  - If fog-of-war is on and everything looks blank:
      - Ensure VisionRadius > 0 in UnityGridDriver.

  Next options

  - Add walls/hazards/blocks to the UnityGridDriver (extend BuildObservation and ApplyAction accordingly).
  - Show action logs or objectives in a simple UI text using the reply.action_name and reply.objective fields.
  - Switch to fixed layouts to validate consistent behavior (same seed and positions each episode).