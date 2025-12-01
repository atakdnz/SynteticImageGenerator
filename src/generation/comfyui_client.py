"""
ComfyUI WebSocket Client for Automated Image Generation

This module handles communication with ComfyUI via WebSocket API to generate images.
"""

import json
import uuid
import io
import websocket
import urllib.request
import urllib.parse
from PIL import Image
from typing import Dict, Any, Optional, Tuple


class ComfyUIClient:
    """Client for interacting with ComfyUI API via WebSocket."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8188):
        """
        Initialize ComfyUI client.

        Args:
            host: ComfyUI server host
            port: ComfyUI server port
        """
        self.host = host
        self.port = port
        self.server_address = f"{host}:{port}"
        self.client_id = str(uuid.uuid4())

    def _get_ws_url(self) -> str:
        """Get WebSocket URL."""
        return f"ws://{self.server_address}/ws?clientId={self.client_id}"

    def _get_http_url(self, endpoint: str) -> str:
        """Get HTTP URL for endpoint."""
        return f"http://{self.server_address}{endpoint}"

    def queue_prompt(self, prompt: Dict[str, Any]) -> str:
        """
        Queue a prompt for execution.

        Args:
            prompt: Workflow prompt dictionary

        Returns:
            Prompt ID

        Raises:
            Exception: If queueing fails
        """
        data = json.dumps({"prompt": prompt, "client_id": self.client_id}).encode('utf-8')
        req = urllib.request.Request(
            self._get_http_url("/prompt"),
            data=data,
            headers={'Content-Type': 'application/json'}
        )

        try:
            with urllib.request.urlopen(req) as response:
                result = json.loads(response.read())
                return result['prompt_id']
        except Exception as e:
            raise Exception(f"Failed to queue prompt: {str(e)}")

    def get_image(self, filename: str, subfolder: str = "", folder_type: str = "output") -> Image.Image:
        """
        Retrieve an image from ComfyUI.

        Args:
            filename: Image filename
            subfolder: Subfolder path
            folder_type: Folder type (output/input/temp)

        Returns:
            PIL Image

        Raises:
            Exception: If image retrieval fails
        """
        data = {"filename": filename, "subfolder": subfolder, "type": folder_type}
        url_values = urllib.parse.urlencode(data)
        url = self._get_http_url(f"/view?{url_values}")

        try:
            with urllib.request.urlopen(url) as response:
                return Image.open(io.BytesIO(response.read()))
        except Exception as e:
            raise Exception(f"Failed to get image: {str(e)}")

    def get_history(self, prompt_id: str) -> Dict[str, Any]:
        """
        Get execution history for a prompt.

        Args:
            prompt_id: Prompt ID

        Returns:
            History dictionary

        Raises:
            Exception: If history retrieval fails
        """
        url = self._get_http_url(f"/history/{prompt_id}")

        try:
            with urllib.request.urlopen(url) as response:
                return json.loads(response.read())
        except Exception as e:
            raise Exception(f"Failed to get history: {str(e)}")

    def track_progress(self, ws: websocket.WebSocket, prompt_id: str, timeout: int = 300) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        Track execution progress via WebSocket.

        Args:
            ws: WebSocket connection
            prompt_id: Prompt ID to track
            timeout: Timeout for receiving messages

        Returns:
            Tuple of (success, outputs_dict)
        """
        ws.settimeout(timeout)
        while True:
            try:
                message = ws.recv()
                if isinstance(message, str):
                    message_data = json.loads(message)
                    msg_type = message_data.get('type', 'unknown')

                    # Print progress
                    if msg_type == 'executing':
                        data = message_data['data']
                        node = data.get('node')
                        if node:
                            print(f"  Executing node: {node}")
                        if data['node'] is None and data['prompt_id'] == prompt_id:
                            # Execution finished
                            print("  Execution complete!")
                            break
                    elif msg_type == 'progress':
                        value = message_data['data'].get('value', 0)
                        max_val = message_data['data'].get('max', 100)
                        print(f"  Progress: {value}/{max_val}")
            except Exception as e:
                print(f"WebSocket error: {str(e)}")
                import traceback
                traceback.print_exc()
                return False, None

        # Get outputs
        history = self.get_history(prompt_id)
        if prompt_id in history:
            outputs = history[prompt_id].get('outputs', {})
            return True, outputs

        return False, None

    def generate_image(
        self,
        workflow: Dict[str, Any],
        positive_prompt: str,
        negative_prompt: str = "",
        timeout: int = 300
    ) -> Optional[Image.Image]:
        """
        Generate a single image using the workflow.

        Args:
            workflow: ComfyUI workflow dictionary
            positive_prompt: Positive prompt text
            negative_prompt: Negative prompt text
            timeout: Timeout in seconds

        Returns:
            Generated PIL Image or None if failed
        """
        # Inject prompts into workflow
        # Note: This assumes specific node IDs. User needs to adjust based on their workflow.
        # Common node IDs: "6" for positive prompt, "7" for negative prompt
        # This is a template - users should modify based on their exported workflow

        workflow_copy = json.loads(json.dumps(workflow))  # Deep copy

        # Find and update prompt nodes (you'll need to adjust node IDs based on your workflow)
        for node_id, node_data in workflow_copy.items():
            if node_data.get("class_type") == "CLIPTextEncode":
                if "positive" in str(node_data.get("_meta", {})).lower() or node_id == "6":
                    node_data["inputs"]["text"] = positive_prompt
                elif "negative" in str(node_data.get("_meta", {})).lower() or node_id == "7":
                    node_data["inputs"]["text"] = negative_prompt

        # Queue prompt
        try:
            prompt_id = self.queue_prompt(workflow_copy)
            print(f"Queued prompt with ID: {prompt_id}")
        except Exception as e:
            print(f"Failed to queue prompt: {e}")
            import traceback
            traceback.print_exc()
            return None

        # Connect WebSocket and track progress
        ws = websocket.WebSocket()
        try:
            print(f"Connecting to WebSocket...")
            ws.connect(self._get_ws_url(), timeout=timeout)
            print(f"WebSocket connected, tracking progress...")
            success, outputs = self.track_progress(ws, prompt_id, timeout=timeout)
            ws.close()
            print(f"WebSocket closed")

            if not success or not outputs:
                print("Generation failed or no outputs")
                return None

            # Extract image from outputs
            # This assumes SaveImage node - adjust based on your workflow
            for node_id, node_output in outputs.items():
                if "images" in node_output:
                    for image_data in node_output["images"]:
                        filename = image_data["filename"]
                        subfolder = image_data.get("subfolder", "")
                        return self.get_image(filename, subfolder)

            print("No images found in outputs")
            return None

        except Exception as e:
            print(f"Error during generation: {e}")
            return None
        finally:
            try:
                ws.close()
            except:
                pass

    def test_connection(self) -> bool:
        """
        Test connection to ComfyUI server.

        Returns:
            True if connection successful
        """
        try:
            url = self._get_http_url("/system_stats")
            with urllib.request.urlopen(url, timeout=5) as response:
                data = json.loads(response.read())
                print(f"ComfyUI connected. System stats: {data}")
                return True
        except Exception as e:
            print(f"Connection test failed: {e}")
            return False


def load_workflow(workflow_path: str) -> Dict[str, Any]:
    """
    Load ComfyUI workflow from JSON file.

    Args:
        workflow_path: Path to workflow JSON file

    Returns:
        Workflow dictionary
    """
    with open(workflow_path, 'r') as f:
        return json.load(f)


# Example usage
if __name__ == "__main__":
    # Test connection
    client = ComfyUIClient(host="127.0.0.1", port=8188)

    if client.test_connection():
        print("✓ ComfyUI connection successful")
    else:
        print("✗ ComfyUI connection failed")
        print("Make sure ComfyUI is running with: python main.py --listen")
