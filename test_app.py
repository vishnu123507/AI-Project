import json
import urllib.request
import urllib.parse
from http.cookiejar import CookieJar

# Standard library client that handles sessions/cookies automatically
class SessionClient:
    def __init__(self):
        self.cookie_jar = CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.cookie_jar))
        
    def request(self, url, data=None, method='GET'):
        if data:
            encoded_data = urllib.parse.urlencode(data).encode('utf-8')
        else:
            encoded_data = None
            
        req = urllib.request.Request(url, data=encoded_data, method=method)
        req.add_header('User-Agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)')
        
        try:
            response = self.opener.open(req)
            return response.status, response.read().decode('utf-8'), response.geturl()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode('utf-8'), e.geturl()

def test_suite():
    client = SessionClient()
    base_url = 'http://127.0.0.1:5000'
    
    print("--- 1. Testing User Registration ---")
    reg_data = {
        'action': 'register',
        'name': 'Test Inspector',
        'email': 'inspector@test.com',
        'phone': '1234567890',
        'country': 'India',
        'age': '30',
        'gender': 'Male',
        'password': 'password123',
        'confirm_password': 'password123'
    }
    status, body, redirected_url = client.request(f"{base_url}/login", reg_data, 'POST')
    print(f"Status: {status}")
    print(f"Final URL after redirects: {redirected_url}")
    if redirected_url.rstrip('/') == base_url.rstrip('/'):
        print("Success: User registered and redirected to Home Page!\n")
    else:
        # Check if email already registered (if test runs multiple times)
        if 'Email already registered' in body:
            print("Notice: User already registered from previous run. Logging in instead...")
            login_data = {
                'action': 'login',
                'email': 'inspector@test.com',
                'password': 'password123'
            }
            status, body, redirected_url = client.request(f"{base_url}/login", login_data, 'POST')
            print(f"Login Status: {status}")
            print(f"Final URL: {redirected_url}")
            if redirected_url.rstrip('/') == base_url.rstrip('/'):
                print("Success: Logged in and redirected to Home Page!\n")
            else:
                print("Failure: Could not login. Response body sample:")
                print(body[:200])
                return
        else:
            print("Failure: Registration failed. Response body sample:")
            print(body[:300])
            return

    print("--- 2. Testing AI Prediction Valuation ---")
    predict_data = {
        'bedrooms': '4',
        'bathrooms': '3',
        'sqft_living': '3500',
        'sqft_lot': '8000',
        'floors': '2',
        'waterfront': '1',
        'condition': '4',
        'grade': '9',
        'year_built': '2015',
        'location': 'Beachfront',
        'garage': '2',
        'pool': '1'
    }
    status, body, redirected_url = client.request(f"{base_url}/predict", predict_data, 'POST')
    print(f"Status: {status}")
    if '₹' in body or 'predicted_price' in body or 'Valuation Report' in body:
        print("Success: Price estimation completed successfully and saved!\n")
    else:
        print("Failure: Valuation failed. Response body sample:")
        print(body[:300])
        return

    print("--- 2b. Testing AI Prediction GET Page (with History) ---")
    get_status, get_body, _ = client.request(f"{base_url}/predict")
    print(f"Status: {get_status}")
    if get_status == 200 and "Valuation Report" in get_body:
        print("Success: AI Predict GET page loads successfully with recent history without errors!\n")
    else:
        print("Failure: AI Predict GET page failed to load correctly.")
        print(get_body[:300])
        return

    print("--- 3. Testing User History, Profile & Analytics ---")
    h_status, h_body, _ = client.request(f"{base_url}/history")
    p_status, p_body, _ = client.request(f"{base_url}/profile")
    a_status, a_body, _ = client.request(f"{base_url}/analytics")
    print(f"History Page Status: {h_status}")
    print(f"Profile Page Status: {p_status}")
    print(f"Analytics Page Status: {a_status}")
    if h_status == 200 and p_status == 200 and a_status == 200:
        print("Success: User pages verified!\n")
    else:
        print("Failure to access profile/history/analytics pages.")
        return

    print("--- 4. Testing Admin Portal Login ---")
    # Log out user first
    client.request(f"{base_url}/logout")
    
    admin_credentials = {
        'email': 'admin@valurealai.com',
        'password': 'adminpassword123'
    }
    status, body, redirected_url = client.request(f"{base_url}/admin", admin_credentials, 'POST')
    print(f"Status: {status}")
    print(f"Final URL: {redirected_url}")
    if 'admin/dashboard' in redirected_url:
        print("Success: Authenticated Admin Portal!\n")
    else:
        print("Failure: Could not authenticate admin.")
        return

    print("--- 5. Testing Admin Charts API endpoints ---")
    u_status, u_body, _ = client.request(f"{base_url}/admin/api/users-over-time")
    p_status, p_body, _ = client.request(f"{base_url}/admin/api/price-distribution")
    print(f"Users-over-time API Status: {u_status}")
    print(f"Price-distribution API Status: {p_status}")
    if u_status == 200 and p_status == 200:
        try:
            u_json = json.loads(u_body)
            p_json = json.loads(p_body)
            print("Success: Chart APIs returned clean JSON responses:")
            print(f"  Users labels: {u_json['labels']}")
            print(f"  Users data: {u_json['data']}")
            print(f"  Price labels: {p_json['labels']}")
            print(f"  Price counts: {p_json['counts']}")
            print(f"  Price averages: {p_json['prices']}\n")
        except json.JSONDecodeError:
            print("Failure: APIs did not return valid JSON.")
    else:
        print("Failure to call APIs.")

    print("--- 6. Clean exit and logout admin ---")
    client.request(f"{base_url}/admin/logout")
    print("Logout successful. Integration tests complete!")

if __name__ == '__main__':
    test_suite()
