/**
 * Cooperative Radar Sensing Intelligence Platform
 * API Service Layer for communication with FastAPI backend (http://127.0.0.1:8000)
 */

const API_BASE_URL = 'http://127.0.0.1:8000';

class ApiService {
  constructor(baseUrl = API_BASE_URL) {
    this.baseUrl = baseUrl;
  }

  async _request(endpoint, options = {}) {
    const url = `${this.baseUrl}${endpoint}`;
    const defaultHeaders = {
      'Content-Type': 'application/json',
      'Accept': 'application/json',
    };

    const config = {
      ...options,
      headers: {
        ...defaultHeaders,
        ...options.headers,
      },
    };

    try {
      const response = await fetch(url, config);

      if (!response.ok) {
        let errorData = null;
        try {
          errorData = await response.json();
        } catch {
          errorData = { detail: response.statusText };
        }
        const error = new Error(errorData.detail || `HTTP Error ${response.status}`);
        error.status = response.status;
        error.data = errorData;
        throw error;
      }

      return await response.json();
    } catch (err) {
      if (err.name === 'TypeError' && err.message.includes('fetch')) {
        const netErr = new Error('Backend server is unreachable. Ensure FastAPI is running on http://127.0.0.1:8000');
        netErr.isNetworkError = true;
        throw netErr;
      }
      throw err;
    }
  }

  /**
   * GET /health - System health and model availability
   */
  async getHealth() {
    return this._request('/health');
  }

  /**
   * GET /network - Radar sensor positions, communication adjacency, and feature definitions
   */
  async getNetwork() {
    return this._request('/network');
  }

  /**
   * GET /demo/{frame_id} - Replay a specific synthetic dataset frame
   */
  async getDemoFrame(frameId = 0) {
    return this._request(`/demo/${frameId}`);
  }

  /**
   * GET /metrics - Evaluated test benchmarks
   */
  async getMetrics() {
    return this._request('/metrics');
  }

  /**
   * POST /predict - Live inference with 5 sensor observations (no ground truth)
   */
  async predictLive(sensors) {
    return this._request('/predict', {
      method: 'POST',
      body: JSON.stringify({ sensors }),
    });
  }
}

export const api = new ApiService();
export default api;

