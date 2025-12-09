import json
import os
import boto3
import requests
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize AWS Bedrock client
def initialize_bedrock():
    try:
        bedrock = boto3.client(
            service_name='bedrock-runtime',
            region_name=os.getenv('AWS_REGION', 'us-east-1'),
            aws_access_key_id=os.getenv(''),
            aws_secret_access_key=os.getenv('')
        )
        print("AWS Bedrock agent initialized successfully")
        return bedrock
    except Exception as e:
        print(f"Failed to initialize Bedrock: {e}")
        print("Make sure your .env file has correct AWS credentials")
        exit(1)

bedrock_client = initialize_bedrock()

# Model ID for Claude 3 Haiku
MODEL_ID = "anthropic.claude-3-haiku-20240307-v1:0"
# Get current time
def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# Make HTTP requests
def http_request(url):
    try:
        print(f"Making request to: {url}")
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"error": f"HTTP request failed: {str(e)}"}

# Call Claude usinf AWS Bedrock
def call_claude(user_message, system_prompt, include_tools=True):
    
    # Define tools
    tools = [
        {
            "name": "http_request",
            "description": "Make HTTP GET requests to fetch data from APIs. Use this to get weather data from wttr.in API.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The URL to make the request to. For weather, use: https://wttr.in/{city}?format=j1"
                    }
                },
                "required": ["url"]
            }
        },
        {
            "name": "get_current_time",
            "description": "Get the current date and time",
            "input_schema": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    ]
    
    try:
        messages = [{"role": "user", "content": user_message}]
        
        # Agentic loop for Claude to use tools
        for iteration in range(5):  
            
            body = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 1000,
                "temperature": 0.7,
                "system": system_prompt,
                "messages": messages
            }
            
            if include_tools:
                body["tools"] = tools
            
            # Call Bedrock
            response = bedrock_client.invoke_model(
                modelId=MODEL_ID,
                body=json.dumps(body)
            )
            
            response_body = json.loads(response['body'].read())
            stop_reason = response_body.get('stop_reason')
            
            # Add calude's response
            messages.append({
                "role": "assistant",
                "content": response_body['content']
            })
            
            # If Claude wants to use a tool
            if stop_reason == 'tool_use':
                tool_results = []
                
                for content_block in response_body['content']:
                    if content_block.get('type') == 'tool_use':
                        tool_name = content_block['name']
                        tool_input = content_block['input']
                        tool_use_id = content_block['id']
                        
                        print(f"Claude is using tool: {tool_name}")
                        
                        # Execute the tool
                        if tool_name == 'http_request':
                            result = http_request(tool_input['url'])
                        elif tool_name == 'get_current_time':
                            result = get_current_time()
                        else:
                            result = {"error": f"Unknown tool: {tool_name}"}
                        
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": tool_use_id,
                            "content": json.dumps(result)
                        })
                
                # Add tool results to messages
                messages.append({
                    "role": "user",
                    "content": tool_results
                })
                
            else:
                # Return the response
                final_text = ""
                for content_block in response_body['content']:
                    if content_block.get('type') == 'text':
                        final_text += content_block['text']
                return final_text
        
        return "Maximum iterations reached. Please try again."
        
    except Exception as e:
        return f"Error calling Claude: {str(e)}"

WEATHER_SYSTEM_PROMPT = """You are a weather assistant with HTTP capabilities.

You can:
1. Make HTTP requests to weather APIs using the http_request tool
2. Process and display weather information based on user queries
3. Provide weather information for locations globally

When a user asks about weather:
1. Extract the city name from their query
2. Use http_request tool with URL: https://wttr.in/{city}?format=j1
3. Parse the JSON response
4. Format the data in a friendly, readable way

When displaying responses:
- Format weather data clearly with emojis
- Include: temperature, conditions, humidity, wind speed
- Handle errors appropriately and inform the user if data is unavailable
- Provide helpful recommendations based on weather

Always be concise but informative."""

# Get current weather for a city
def get_weather(city: str):
    query = f"What is the current weather in {city}?"
    return call_claude(query, WEATHER_SYSTEM_PROMPT)


# Get weather forecast for a city
def get_forecast(city: str, days: int = 3):
    query = f"What is the {days}-day weather forecast for {city}?"
    return call_claude(query, WEATHER_SYSTEM_PROMPT)

# Compare weather between two cities
def weather_comparison(city1: str, city2: str):
    query = f"Compare the current weather between {city1} and {city2}. Which has better weather?"
    return call_claude(query, WEATHER_SYSTEM_PROMPT)

# Get activity recommendations based on weather
def activity_recommendation(city: str, activity: str):
    query = f"I want to {activity} in {city}. Check the weather and advise if it's suitable."
    return call_claude(query, WEATHER_SYSTEM_PROMPT)

# Main execution
if __name__ == "__main__":
    print("Weather AI Agent - Claude 3 Haiku")
    
    try:
        # Simple weather query
        print("\nSample Execution: Current weather")
        print(get_weather("Bangalore"))
        
        # Interactive mode
        print("Ask me about weather!")
        print("Commands: 'quit' to exit, 'help' for examples")
        
        
        while True:
            user_input = input("\n You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print(" Goodbye!")
                break
            
            if user_input.lower() == 'help':
                print("""
–––Example questions:
- What's the weather in London?
- Compare weather in Paris and Rome
- Should I go hiking in Seattle today?
- What's the 5-day forecast for Tokyo?
                """)
                continue
            
            if not user_input:
                continue
            
            try:
                response = call_claude(user_input, WEATHER_SYSTEM_PROMPT)
                print(f"\n Agent: {response}")
            except Exception as e:
                print(f"Error: {str(e)}")
                print("Try rephrasing your question or check your AWS credentials")
    
    except KeyboardInterrupt:
        print("\n\nGoodbye!")
    except Exception as e:
        print(f"\n Setup Error: {str(e)}")
        print("\n Troubleshooting:")
        print("1. Check your .env file has AWS credentials")
        print("2. Verify AWS Bedrock is enabled in your region")
        print("3. Ensure your IAM user has bedrock:InvokeModel permission")